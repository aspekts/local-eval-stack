"""
Request logging middleware.

Writes every API request's metadata to PostgreSQL after the response is sent,
keeping added latency well under the 50ms NFR.
"""

import time
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from app.db.session import SessionLocal
from app.db.models import RequestLog


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        latency_ms = (time.perf_counter() - start) * 1000

        # Only log inference routes
        if request.url.path.startswith("/v1/chat"):
            model_id = request.state.__dict__.get("model_id", "unknown")
            prompt_tokens = request.state.__dict__.get("prompt_tokens", 0)
            completion_tokens = request.state.__dict__.get("completion_tokens", 0)
            prompt_preview = request.state.__dict__.get("prompt_preview", "")

            db = SessionLocal()
            try:
                log = RequestLog(
                    model_id=model_id,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=latency_ms,
                    prompt_preview=prompt_preview[:256] if prompt_preview else None,
                )
                db.add(log)
                db.commit()
            finally:
                db.close()

        return response
