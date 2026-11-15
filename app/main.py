"""HTTP layer over the RAG pipeline.   Run:  uv run fastapi dev

Thin on purpose: every answer goes through `RAGPipeline.ask()`, the same call the
chat CLI and the eval harness use, so the web UI shows exactly what we measure.

    GET  /             the in-app chat page (app/static/index.html)
    POST /api/chat     question + client-held history -> answer + retrieved chunks
    GET  /api/search   retrieval only, no LLM (like scripts/search.py)
    GET  /api/health   DB reachable + chunk count
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag.config import settings
from rag.pipeline import RAGPipeline
from rag.retrieve import RetrievedChunk, retrieve

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the embedding model and open the DB connection once, not per request.
    app.state.pipeline = RAGPipeline()
    yield
    app.state.pipeline.conn.close()


app = FastAPI(title="Lanternly RAG", lifespan=lifespan)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    # The server is stateless: the browser sends the conversation so far.
    history: list[Message] = []


class Chunk(BaseModel):
    doc_path: str
    chunk_index: int
    score: float
    content: str


class ChatResponse(BaseModel):
    answer: str
    chunks: list[Chunk]


def _to_chunks(chunks: list[RetrievedChunk]) -> list[Chunk]:
    return [Chunk(doc_path=c.doc_path, chunk_index=c.chunk_index, score=c.score, content=c.content)
            for c in chunks]


# Plain `def` endpoints: the pipeline is blocking (DB, embeddings, LLM HTTP call),
# so FastAPI runs these in its threadpool instead of on the event loop.
@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        answer = app.state.pipeline.ask(req.question, [m.model_dump() for m in req.history])
    except RuntimeError as e:  # e.g. OPENROUTER_API_KEY not set
        raise HTTPException(status_code=503, detail=str(e))
    return ChatResponse(answer=answer.text, chunks=_to_chunks(answer.chunks))


@app.get("/api/search", response_model=list[Chunk])
def search(q: str = Query(min_length=1), k: int = Query(settings.top_k, ge=1, le=50)) -> list[Chunk]:
    p = app.state.pipeline
    return _to_chunks(retrieve(p.conn, p.embedder, q, k))


@app.get("/api/health")
def health() -> dict:
    try:
        n = app.state.pipeline.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    except psycopg.errors.UndefinedTable:
        raise HTTPException(status_code=503, detail="No chunks table yet: run `uv run python -m scripts.ingest`.")
    return {"status": "ok", "chunks": n, "llm_model": settings.llm_model, "top_k": settings.top_k}



@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
