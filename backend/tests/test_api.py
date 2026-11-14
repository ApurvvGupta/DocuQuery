"""Integration tests for DocuQuery FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "DocuQuery API"

    def test_health_includes_vectorstore_info(self, client):
        response = client.get("/health")
        data = response.json()
        assert "vectorstore" in data
        assert "embedding_provider" in data


class TestDocumentEndpoints:
    def test_list_documents_empty(self, client):
        """Listing documents should return a list (possibly empty)."""
        response = client.get("/api/documents/list")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_upload_rejects_invalid_filetype(self, client):
        """Upload should reject non-PDF/TXT files."""
        response = client.post(
            "/api/documents/upload",
            files={"file": ("test.docx", b"some content", "application/octet-stream")},
        )
        assert response.status_code == 400
        assert "Only .pdf and .txt" in response.json()["detail"]

    def test_upload_txt_success(self, client):
        """Upload of a .txt file should succeed and return document metadata."""
        content = b"This is a test document with enough content for chunking and indexing."
        response = client.post(
            "/api/documents/upload",
            files={"file": ("sample.txt", content, "text/plain")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["filename"] == "sample.txt"
        assert data["total_pages"] == 1
        assert data["total_chunks"] >= 1
        assert "doc_id" in data

    def test_delete_nonexistent_returns_404(self, client):
        """Deleting a document that doesn't exist should return 404."""
        response = client.delete("/api/documents/nonexistent_id")
        assert response.status_code == 404

    def test_query_with_empty_store(self, client):
        """Querying with no documents should return a 'not found' style answer."""
        response = client.post(
            "/api/documents/query",
            json={"question": "What is this about?", "top_k": 2},
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "citations" in data
