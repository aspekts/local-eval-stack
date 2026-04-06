"""
/v1/chat/completions — OpenAI-compatible endpoint.

Routes requests to the appropriate llama.cpp server based on the `model` field,
optionally prepending RAG context when `use_rag: true` is present in the body.
"""

from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app.config import settings
from app.routers.rag import retrieve_context

router = APIRouter()

_LLAMA_CPP_TIMEOUT = 120.0  # seconds


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    use_rag: bool = False
    temperature: float = 0.7
    max_tokens: int = 512
    stream: bool = False

    model_config = {"extra": "allow"}


@router.post("/v1/chat/completions")
async def chat_completions(payload: ChatCompletionRequest, request: Request):
    backend_url = settings.model_backends.get(payload.model)
    if backend_url is None:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown model '{payload.model}'. Available: {list(settings.model_backends)}",
        )

    messages = list(payload.messages)

    if payload.use_rag:
        user_text = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
        )
        rag_context, rag_sources = await retrieve_context(user_text)
        if rag_context:
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": (
                        "Answer using ONLY the context below. "
                        "Do not use prior knowledge.\n\n"
                        f"CONTEXT:\n{rag_context}"
                    ),
                },
            )
    else:
        rag_sources = []

    upstream_payload = {
        "model": payload.model,
        "messages": messages,
        "temperature": payload.temperature,
        "max_tokens": payload.max_tokens,
        "stream": payload.stream,
    }

    async with httpx.AsyncClient(timeout=_LLAMA_CPP_TIMEOUT) as client:
        try:
            upstream = await client.post(
                f"{backend_url}/v1/chat/completions", json=upstream_payload
            )
            upstream.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        except httpx.ConnectError:
            raise HTTPException(
                status_code=503, detail=f"llama.cpp backend unreachable: {backend_url}"
            )

    data = upstream.json()

    # Annotate request state for the logging middleware
    usage = data.get("usage", {})
    request.state.model_id = payload.model
    request.state.prompt_tokens = usage.get("prompt_tokens", 0)
    request.state.completion_tokens = usage.get("completion_tokens", 0)
    request.state.prompt_preview = (
        messages[-1]["content"] if messages else ""
    )

    if rag_sources:
        data["rag_sources"] = rag_sources

    return data
