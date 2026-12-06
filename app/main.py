"""HTTP layer over the RAG pipeline.   Run:  uv run fastapi dev

Thin on purpose: every answer goes through `RAGPipeline.ask()`, the same call the
chat CLI and the eval harness use, so the web UI shows exactly what we measure.

    GET  /             the in-app chat page (app/static/index.html)
    POST /api/chat     question + client-held history -> answer + retrieved chunks
    GET  /api/search   retrieval only, no LLM (like scripts/search.py); ?mode=vector|hybrid
    GET  /api/health   DB reachable + chunk count
    GET  /api/eval/config          current .env defaults + golden-set categories
    POST /api/eval/run             start a golden-set run with the given knobs (background)
    GET  /api/eval/status          progress of the running eval
    GET  /api/eval/runs            saved runs (summary only), newest first
    GET  /api/eval/runs/{run_id}   one saved run with per-question detail
"""
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag.config import settings
from rag.evaluate import EvalParams, list_reports, load_golden, load_report, run_eval, save_report
from rag.pipeline import RAGPipeline
from rag.retrieve import RetrievedChunk, retrieve

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the embedding model and open the DB connection once, not per request.
    app.state.pipeline = RAGPipeline()
    app.state.eval = {"running": False, "phase": "idle", "done": 0, "total": 0,
                      "error": None, "last_run_id": None}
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
    search_query: str  # what retrieval searched (the question, or its history-aware rewrite)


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
    return ChatResponse(answer=answer.text, chunks=_to_chunks(answer.chunks),
                        search_query=answer.search_query)


@app.get("/api/search", response_model=list[Chunk])
def search(q: str = Query(min_length=1), k: int = Query(settings.top_k, ge=1, le=50),
           mode: Literal["vector", "hybrid"] | None = None) -> list[Chunk]:
    p = app.state.pipeline
    return _to_chunks(retrieve(p.conn, p.embedder, q, k, mode=mode or p.retrieval_mode))


@app.get("/api/health")
def health() -> dict:
    try:
        n = app.state.pipeline.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    except psycopg.errors.UndefinedTable:
        raise HTTPException(status_code=503, detail="No chunks table yet: run `uv run python -m scripts.ingest`.")
    return {"status": "ok", "chunks": n, "llm_model": settings.llm_model,
            "prompt_style": app.state.pipeline.prompt_style,
            "retrieval_mode": app.state.pipeline.retrieval_mode, "top_k": settings.top_k}



# ---- Evaluate tab ---------------------------------------------------------------
# One run at a time, in a background thread: a full run is ~60 LLM calls (an answer + 2
# judge calls per question) and takes minutes, longer than an HTTP request.

class EvalRunRequest(BaseModel):
    top_k: int = Field(settings.top_k, ge=1, le=50)
    llm_model: str = settings.llm_model
    prompt_style: Literal["naive", "grounded"] = settings.prompt_style
    retrieval_mode: Literal["vector", "hybrid"] = settings.retrieval_mode
    judge_model: str = settings.judge_model
    chunk_strategy: Literal["fixed", "markdown"] = settings.chunk_strategy
    chunk_size: int = Field(settings.chunk_size, ge=50, le=8000)
    chunk_overlap: int = Field(settings.chunk_overlap, ge=0)
    query_rewrite: bool = settings.query_rewrite
    reindex: bool = False
    categories: list[str] | None = None
    label: str = ""


_eval_lock = threading.Lock()


def _run_eval_in_background(params: EvalParams) -> None:
    st = app.state.eval

    def progress(phase: str, done: int, total: int) -> None:
        st.update(phase=phase, done=done, total=total)

    try:
        report = run_eval(params, progress)
        st["last_run_id"] = save_report(report).stem
        st["phase"] = "finished"
    except Exception as e:
        st.update(phase="failed", error=str(e))
    finally:
        st["running"] = False
        _eval_lock.release()


@app.get("/api/eval/config")
def eval_config() -> dict:
    golden = load_golden()
    cats: dict[str, int] = {}
    for g in golden:
        cats[g["category"]] = cats.get(g["category"], 0) + 1
    return {"defaults": EvalRunRequest().model_dump(), "categories": cats, "n_questions": len(golden),
            "embed_model": settings.embed_model}


@app.post("/api/eval/run", status_code=202)
def eval_run(req: EvalRunRequest) -> dict:
    if req.chunk_strategy == "fixed" and req.chunk_overlap >= req.chunk_size:
        raise HTTPException(status_code=422, detail="chunk_overlap must be smaller than chunk_size")
    if not _eval_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="An eval run is already in progress.")
    try:
        from rag.llm import get_client
        get_client()  # fail fast with a 503 if the OpenRouter key is missing
    except RuntimeError as e:
        _eval_lock.release()
        raise HTTPException(status_code=503, detail=str(e))
    app.state.eval.update(running=True, phase="starting", done=0, total=0, error=None)
    threading.Thread(target=_run_eval_in_background, args=(EvalParams(**req.model_dump()),),
                     daemon=True).start()
    return {"started": True}


@app.get("/api/eval/status")
def eval_status() -> dict:
    return app.state.eval


@app.get("/api/eval/runs")
def eval_runs() -> list[dict]:
    return list_reports()


@app.get("/api/eval/runs/{run_id}")
def eval_run_detail(run_id: str) -> dict:
    report = load_report(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail="No such run.")
    return report


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
