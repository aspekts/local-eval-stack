"""
RAG pipeline: ingestion and retrieval.

Chunk budget is capped at ~1,000 tokens (≈750 words) to protect TTFT latency.
"""

from typing import Any

import chromadb
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from app.config import settings

router = APIRouter()

_EMBED_MODEL = "all-MiniLM-L6-v2"
_COLLECTION_NAME = "documents"
_MAX_CHUNK_TOKENS = 1000
_TOP_K = 3
_WORDS_PER_TOKEN = 0.75  # rough estimate

_embedder: SentenceTransformer | None = None
_chroma_client: chromadb.HttpClient | None = None
_collection = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(_EMBED_MODEL)
    return _embedder


def _get_collection():
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.HttpClient(
            host=settings.chroma_host, port=settings.chroma_port
        )
        _collection = _chroma_client.get_or_create_collection(_COLLECTION_NAME)
    return _collection


def _chunk_text(text: str, max_words: int = 200) -> list[str]:
    words = text.split()
    return [
        " ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)
    ]


class IngestRequest(BaseModel):
    documents: list[dict[str, Any]]  # [{id, text, metadata}]


class IngestResponse(BaseModel):
    ingested: int


@router.post("/v1/rag/ingest", response_model=IngestResponse)
async def ingest(payload: IngestRequest):
    embedder = _get_embedder()
    collection = _get_collection()

    ids, texts, metadatas = [], [], []
    for doc in payload.documents:
        chunks = _chunk_text(doc["text"])
        for i, chunk in enumerate(chunks):
            ids.append(f"{doc['id']}_chunk_{i}")
            texts.append(chunk)
            metadatas.append({**doc.get("metadata", {}), "source_id": doc["id"], "chunk": i})

    if not texts:
        raise HTTPException(status_code=400, detail="No text content to ingest.")

    embeddings = embedder.encode(texts, show_progress_bar=False).tolist()
    collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    return IngestResponse(ingested=len(texts))


async def retrieve_context(query: str) -> tuple[str, list[dict]]:
    """Return (context_string, source_list) capped at ~1,000 tokens."""
    embedder = _get_embedder()
    collection = _get_collection()

    query_embedding = embedder.encode([query], show_progress_bar=False).tolist()[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=_TOP_K,
        include=["documents", "metadatas", "distances"],
    )

    context_parts: list[str] = []
    sources: list[dict] = []
    token_budget = _MAX_CHUNK_TOKENS

    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []

    for doc, meta in zip(docs, metas):
        estimated_tokens = int(len(doc.split()) / _WORDS_PER_TOKEN)
        if estimated_tokens > token_budget:
            break
        context_parts.append(doc)
        sources.append(meta)
        token_budget -= estimated_tokens

    return "\n\n".join(context_parts), sources
