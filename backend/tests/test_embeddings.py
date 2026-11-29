"""Unit tests for DocuQuery embedding service module."""

import pytest
from app.core.embeddings import EmbeddingService


class TestEmbeddingService:
    """Tests for embedding generation (falls back to mock without API key)."""

    def setup_method(self):
        self.service = EmbeddingService()

    def test_embed_texts_returns_correct_count(self):
        """Should return one embedding per input text."""
        texts = ["hello world", "foo bar baz"]
        embeddings = self.service.embed_texts(texts)
        assert len(embeddings) == 2

    def test_embedding_dimensionality(self):
        """Mock embeddings should be 1536-dimensional (matching text-embedding-3-small)."""
        embeddings = self.service.embed_texts(["test"])
        assert len(embeddings[0]) == 1536

    def test_embed_empty_list(self):
        """Empty input should return empty list."""
        assert self.service.embed_texts([]) == []

    def test_embed_query_returns_flat_vector(self):
        """embed_query should return a flat list of floats."""
        vec = self.service.embed_query("search term")
        assert isinstance(vec, list)
        assert all(isinstance(v, float) for v in vec)

    def test_deterministic_mock_embeddings(self):
        """Same input text should produce identical mock embeddings."""
        e1 = self.service.embed_texts(["deterministic"])
        e2 = self.service.embed_texts(["deterministic"])
        assert e1 == e2

    def test_fallback_embeddings_are_unit_normalized(self):
        """Fallback vectors should be L2-normalized for ChromaDB cosine distance."""
        import numpy as np

        service = EmbeddingService(api_key="")
        vec = np.array(service.embed_query("quarterly earnings report"))
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-6)
        assert service.provider == "local-hash-fallback"

    def test_fallback_lexical_similarity_ranking(self):
        """Topically overlapping texts should score higher cosine similarity than unrelated text."""
        import numpy as np

        service = EmbeddingService(api_key="")
        q = np.array(service.embed_query("What were the Q3 revenues and profit margins?"))
        relevant = np.array(service.embed_query("Q3 revenues grew 14% while profit margins improved."))
        unrelated = np.array(service.embed_query("Chocolate cake baking instructions at 350 degrees."))
        assert float(np.dot(q, relevant)) > float(np.dot(q, unrelated))

    def test_punctuation_only_text_remains_valid(self):
        """Texts without alphanumeric tokens should still produce normalized vectors."""
        import numpy as np

        service = EmbeddingService(api_key="")
        vec = np.array(service.embed_query("... --- !!!"))
        assert len(vec) == 1536
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-6)
