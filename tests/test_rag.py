"""Integration-style test for the RAG ingest + retrieval flow."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def mock_chroma_and_embedder():
    """Patch ChromaDB and SentenceTransformer so tests run without services."""
    fake_collection = MagicMock()
    fake_collection.upsert = MagicMock()
    fake_collection.query = MagicMock(
        return_value={
            "documents": [["This is a test chunk about Sendix Section 12."]],
            "metadatas": [[{"source_id": "doc1", "chunk": 0}]],
            "distances": [[0.12]],
        }
    )

    fake_embedder = MagicMock()
    fake_embedder.encode = MagicMock(return_value=[[0.1] * 384])

    with (
        patch("app.routers.rag._get_embedder", return_value=fake_embedder),
        patch("app.routers.rag._get_collection", return_value=fake_collection),
    ):
        # Reset module-level singletons
        import app.routers.rag as rag_module
        rag_module._embedder = fake_embedder
        rag_module._collection = fake_collection
        yield fake_collection


def test_ingest_returns_count():
    resp = client.post(
        "/v1/rag/ingest",
        json={
            "documents": [
                {
                    "id": "doc1",
                    "text": "Sendix Section 12 establishes the oversight body.",
                    "metadata": {"source": "sendix-corpus"},
                }
            ]
        },
    )
    assert resp.status_code == 200
    assert resp.json()["ingested"] >= 1


def test_ingest_empty_raises():
    resp = client.post("/v1/rag/ingest", json={"documents": []})
    # Empty document list should produce no chunks → 400
    assert resp.status_code == 400
