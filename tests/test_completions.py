"""Unit tests for the /v1/chat/completions router."""

import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

_FAKE_BACKEND_RESPONSE = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from the mock model."},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
}


@pytest.fixture()
def mock_llama_backend():
    """Patch httpx.AsyncClient.post to return a fake llama.cpp response."""
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json.return_value = _FAKE_BACKEND_RESPONSE
    mock_response.raise_for_status = lambda: None

    with patch("app.routers.completions.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client_cls.return_value = mock_client
        yield mock_client


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_completions_known_model(mock_llama_backend):
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "gemma-4-e4b",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["message"]["content"] == "Hello from the mock model."


def test_completions_unknown_model():
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "does-not-exist",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert resp.status_code == 422
    assert "Unknown model" in resp.json()["detail"]
