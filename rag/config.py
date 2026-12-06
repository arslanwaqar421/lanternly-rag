"""All settings live in .env so we can change one knob at a time between experiments."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"
EVAL_FILE = ROOT / "data" / "eval" / "golden.jsonl"


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "deepseek/deepseek-chat")
    # Model that grades answers in the eval. Defaults to LLM_MODEL; a stronger judge is better.
    judge_model: str = os.getenv("JUDGE_MODEL", "") or os.getenv("LLM_MODEL", "deepseek/deepseek-chat")
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    database_url: str = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5433/rag")
    # "fixed" = Stage 1 character window; "markdown" = Stage 3 heading/table-aware splitter.
    chunk_strategy: str = os.getenv("CHUNK_STRATEGY", "markdown")
    # Window size for "fixed"; max chunk size (heading prefix included) for "markdown".
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    # Only used by "fixed".
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    # Which system prompt the pipeline uses: "naive" (Stage 1 baseline) or "grounded".
    prompt_style: str = os.getenv("PROMPT_STYLE", "grounded").strip().lower()
    # "vector" = Stage 1 pure cosine search; "hybrid" = keyword + vector fused with RRF (Stage 3).
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower()
    # Stage 3: rewrite follow-ups into a standalone query (using chat history) before retrieval.
    query_rewrite: bool = os.getenv("QUERY_REWRITE", "true").strip().lower() in ("1", "true", "yes", "on")


settings = Settings()
