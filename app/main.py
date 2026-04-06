from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.db.session import Base, engine
from app.middleware.logging import RequestLoggingMiddleware
from app.routers import completions, rag


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="Local-Eval-Stack",
    description="Self-hosted OpenAI-compatible inference gateway with RAG pipeline.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(RequestLoggingMiddleware)

app.include_router(completions.router)
app.include_router(rag.router)


@app.get("/health")
async def health():
    return {"status": "ok"}
