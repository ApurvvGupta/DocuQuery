"""Integration tests for DocuQuery FastAPI endpoints backed by ChromaDB."""

import uuid
import chromadb
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.config import Settings
from app.core.vectorstore import ChromaVectorStore
from app.api.routes import create_services, get_services


@pytest.fixture
def client(tmp_path):
    """Provide a TestClient backed by an isolated ChromaDB EphemeralClient per test."""
    store = ChromaVectorStore(
        collection_name=f"api_test_{uuid.uuid4().hex[:8]}",
        client=chromadb.EphemeralClient(),
    )
    cfg = Settings(
        openai_api_key="",
        chroma_persist_dir=str(tmp_path / "chroma"),
        upload_dir=str(tmp_path / "uploads"),
        chunk_size=100,
        chunk_overlap=20,
    )
    services = create_services(settings=cfg, vectorstore=store)
    app.dependency_overrides[get_services] = lambda: services
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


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
        assert data["vectorstore"] == "ChromaDB"
        assert "embedding_provider" in data
        assert data["chroma"]["total_chunks"] == 0
        assert data["chroma"]["total_documents"] == 0


class TestDocumentEndpoints:
    def test_list_documents_empty(self, client):
        """Listing documents should return an empty list on fresh ChromaDB collection."""
        response = client.get("/api/documents/list")
        assert response.status_code == 200
        assert response.json() == []

    def test_upload_rejects_invalid_filetype(self, client):
        """Upload should reject unsupported file extensions."""
        response = client.post(
            "/api/documents/upload",
            files={"file": ("test.docx", b"some content", "application/octet-stream")},
        )
        assert response.status_code == 400
        assert "Only .pdf, .txt, and .md" in response.json()["detail"]

    def test_upload_rejects_empty_file_with_400(self, client):
        """Empty files should return 400 rather than 500."""
        response = client.post(
            "/api/documents/upload",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert response.status_code == 400

    def test_upload_whitespace_txt_returns_400(self, client):
        """Whitespace-only documents should return 400 (no extractable text)."""
        response = client.post(
            "/api/documents/upload",
            files={"file": ("blank.txt", b"   \n\t  ", "text/plain")},
        )
        assert response.status_code == 400
        assert "no extractable text" in response.json()["detail"]

    def test_upload_txt_success_and_lifecycle(self, client):
        """Upload, list, inspect chunks, query with citation, and delete a document."""
        content = b"Q3 enterprise revenues increased by 14 percent due to cloud subscriptions."
        upload_res = client.post(
            "/api/documents/upload",
            files={"file": ("sample.txt", content, "text/plain")},
        )
        assert upload_res.status_code == 200
        data = upload_res.json()
        doc_id = data["doc_id"]
        assert data["filename"] == "sample.txt"
        assert data["total_pages"] == 1
        assert data["total_chunks"] >= 1
        assert data["already_indexed"] is False

        # Listed in ChromaDB catalog
        list_res = client.get("/api/documents/list")
        assert list_res.status_code == 200
        docs = list_res.json()
        assert len(docs) == 1
        assert docs[0]["doc_id"] == doc_id

        # Document detail & chunk inspection
        detail_res = client.get(f"/api/documents/{doc_id}")
        assert detail_res.status_code == 200
        assert detail_res.json()["page_numbers"] == [1]

        chunks_res = client.get(f"/api/documents/{doc_id}/chunks")
        assert chunks_res.status_code == 200
        assert chunks_res.json()["total_chunks"] == data["total_chunks"]
        assert "Q3 enterprise revenues" in chunks_res.json()["chunks"][0]["text"]

        # Stats endpoint reflects ChromaDB counts
        stats_res = client.get("/api/documents/stats")
        assert stats_res.status_code == 200
        assert stats_res.json()["total_documents"] == 1
        assert stats_res.json()["total_chunks"] == data["total_chunks"]

        # Grounded query returns citations
        query_res = client.post(
            "/api/documents/query",
            json={"question": "How much did Q3 revenues grow?", "doc_id": doc_id, "top_k": 2},
        )
        assert query_res.status_code == 200
        q_data = query_res.json()
        assert len(q_data["citations"]) >= 1
        assert q_data["citations"][0]["doc_id"] == doc_id
        assert q_data["citations"][0]["page_number"] == 1

        # Delete removes from ChromaDB
        del_res = client.delete(f"/api/documents/{doc_id}")
        assert del_res.status_code == 200
        assert del_res.json()["deleted_chunks"] == data["total_chunks"]
        assert client.get("/api/documents/list").json() == []
        assert client.get(f"/api/documents/{doc_id}").status_code == 404

    def test_deduplicate_reuses_existing_chromadb_doc(self, client):
        content = b"Repeated compliance handbook text for deduplication check."
        r1 = client.post(
            "/api/documents/upload?deduplicate=true",
            files={"file": ("handbook.txt", content, "text/plain")},
        )
        r2 = client.post(
            "/api/documents/upload?deduplicate=true",
            files={"file": ("handbook.txt", content, "text/plain")},
        )
        assert r1.status_code == 200 and r2.status_code == 200
        assert r2.json()["already_indexed"] is True
        assert r2.json()["doc_id"] == r1.json()["doc_id"]
        assert len(client.get("/api/documents/list").json()) == 1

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
        assert "No relevant documents" in data["answer"]
        assert data["citations"] == []

    def test_query_rejects_invalid_page_range(self, client):
        response = client.post(
            "/api/documents/query",
            json={"question": "What?", "page_min": 5, "page_max": 2},
        )
        assert response.status_code == 400

    def test_document_catalog_persists_across_service_restart(self, tmp_path):
        """Documents indexed in PersistentClient survive backend service re-instantiation."""
        persist_dir = str(tmp_path / "persistent_chroma")
        cfg = Settings(openai_api_key="", chroma_persist_dir=persist_dir)

        s1 = create_services(settings=cfg)
        app.dependency_overrides[get_services] = lambda: s1
        try:
            c1 = TestClient(app)
            up = c1.post(
                "/api/documents/upload",
                files={"file": ("persist.txt", b"Persistent ChromaDB catalog check.", "text/plain")},
            )
            assert up.status_code == 200
            doc_id = up.json()["doc_id"]
        finally:
            app.dependency_overrides.clear()

        # Simulate fresh process/worker loading same ChromaDB directory
        s2 = create_services(settings=cfg)
        app.dependency_overrides[get_services] = lambda: s2
        try:
            c2 = TestClient(app)
            listed = c2.get("/api/documents/list").json()
            assert len(listed) == 1
            assert listed[0]["doc_id"] == doc_id
            assert listed[0]["filename"] == "persist.txt"
        finally:
            app.dependency_overrides.clear()

    def test_upload_markdown_and_hybrid_vs_dense_query(self, client):
        """Markdown files should split into heading sections and support hybrid/dense queries."""
        md_bytes = (
            b"# Intro\nWelcome to DocuQuery.\n\n"
            b"## ChromaDB Storage\nVectors and metadata persist in ChromaDB collections.\n"
        )
        up = client.post(
            "/api/documents/upload",
            files={"file": ("architecture.md", md_bytes, "text/markdown")},
        )
        assert up.status_code == 200
        up_data = up.json()
        doc_id = up_data["doc_id"]
        assert up_data["total_pages"] == 2

        chunks_res = client.get(f"/api/documents/{doc_id}/chunks")
        assert chunks_res.status_code == 200
        sections = [c["section_title"] for c in chunks_res.json()["chunks"]]
        assert sections == ["Intro", "ChromaDB Storage"]

        hybrid_q = client.post(
            "/api/documents/query",
            json={
                "question": "Where do vectors persist?",
                "doc_id": doc_id,
                "retrieval_mode": "hybrid",
                "top_k": 2,
            },
        )
        assert hybrid_q.status_code == 200
        h_data = hybrid_q.json()
        assert h_data["retrieval_mode"] == "hybrid"
        assert h_data["citations"][0]["section_title"] == "ChromaDB Storage"

        dense_q = client.post(
            "/api/documents/query",
            json={
                "question": "Where do vectors persist?",
                "doc_id": doc_id,
                "retrieval_mode": "dense",
                "top_k": 2,
            },
        )
        assert dense_q.status_code == 200
        assert dense_q.json()["retrieval_mode"] == "dense"
