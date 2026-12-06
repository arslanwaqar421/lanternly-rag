# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A staged **learning project**: a RAG support chatbot for "Lanternly", a fictional SaaS. Stage 1 (naive RAG) is done on purpose with known weaknesses; Stage 2 (eval harness: recall@k, MRR, LLM-judged correctness & faithfulness → baseline report) is done; Stage 3 fixes one gap at a time, each behind a `.env` knob, and re-measures. See the stage table and the "gaps we left in on purpose" table in `README.md`.

**The naivety is intentional.** Don't "fix" the deliberate Stage 1 gaps (no metadata, fixed k, missing bge query prefix) unless the task is explicitly to work on that stage. Gaps already fixed in Stage 3 sit behind `.env` knobs that default to the fix (`PROMPT_STYLE`, `RETRIEVAL_MODE`, `QUERY_REWRITE`, `CHUNK_STRATEGY`); the old value reproduces Stage 1. When you do fix one, change one knob at a time so the eval can attribute the difference, and keep the explanatory comments style (each module's docstring says what it deliberately doesn't do).

## Commands

No test suite, linter, or build step exists. Dependencies are managed with **uv** (`pyproject.toml` + `uv.lock`, Python pinned to 3.12 in `.python-version`). Never use pip or a requirements.txt; add deps with `uv add <pkg>`. Torch comes from the PyTorch CPU index on Linux/Windows (see `[tool.uv.sources]`). Run everything as modules from the repo root (imports are `rag.*` / `scripts.*`):

```bash
docker compose up -d                      # Postgres 17 + pgvector on localhost:5433 (user/pass/db: rag)
uv sync
cp .env.example .env                      # needs OPENROUTER_API_KEY
uv run python -m scripts.ingest                  # drops & recreates the chunks table, re-embeds all docs
uv run python -m scripts.search "ERR_4013" -k 8  # retrieval only, no LLM, free — main debugging tool
uv run python -m scripts.chat --show-chunks      # interactive bot; /sources, /reset, /quit
uv run python -m scripts.evaluate -k 8 --label k=8  # golden-set eval -> results/eval-*.json (flags override .env)
uv run fastapi dev                               # web app on :8000 (entrypoint app.main:app set in [tool.fastapi])
```

Re-run `ingest` after changing `CHUNK_STRATEGY`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `EMBED_MODEL`, chunking code, or docs. `TOP_K` takes effect without re-ingesting.

## Architecture

- **Config** (`rag/config.py`): every experiment knob comes from `.env` via a frozen `Settings` dataclass, evaluated at import time. Paths `DOCS_DIR` and `EVAL_FILE` are defined here.
- **Ingest** (`scripts/ingest.py`): `data/docs/*.md` → `chunking.chunk_text` (`CHUNK_STRATEGY`: `fixed` = Stage 1 character windows, `markdown` = heading-aware sections with a heading-path prefix, tables split between rows with the header repeated) → `Embedder.embed` (local sentence-transformers, normalized vectors) → `db.reset_schema` (drops table; vector dim comes from the model) → bulk insert into the single `chunks` table (`doc_path`, `chunk_index`, `content`, `embedding`). No ANN index — exact search.
- **Retrieve** (`rag/retrieve.py`): `RETRIEVAL_MODE=vector` is the Stage 1 query (pgvector cosine distance `<=>`, score = `1 - distance`); `hybrid` (default) fuses that ranking with a keyword ranking (query lexemes from `to_tsvector`, scored by summed BM25 IDF, weak hits trimmed) using Reciprocal Rank Fusion, score = RRF score. Computed on the fly: no tsvector column, no re-ingest to switch.
- **Pipeline** (`rag/pipeline.py`): `RAGPipeline.ask(question, history)` → with history and `QUERY_REWRITE` on, one LLM call (`rag/rewrite.py`) condenses the follow-up into a standalone search query, used for retrieval only (`Answer.search_query`) → retrieve → chunks joined into the system prompt picked by `PROMPT_STYLE` (`PROMPTS` dict: `naive` = Stage 1, `grounded`) → history + question → `llm.chat`. **This is the single entry point shared by the chat CLI and the (Stage 2) eval harness**, so measured behaviour equals user-facing behaviour — new eval code should call `ask()` rather than reimplement the loop.
- **Web app** (`app/main.py`): thin FastAPI layer. The lifespan builds one `RAGPipeline` (DB connection + embedder) on `app.state`; endpoints are sync `def` because the pipeline blocks. The server is stateless: the browser keeps chat history and sends it with each `POST /api/chat`. A missing OpenRouter key surfaces as 503. `app/static/index.html` is a single vanilla-JS page served at `/`, with no build step.
- **Eval** (`rag/evaluate.py`): runs each golden question through `RAGPipeline.ask()` (with its `history`), scores recall@k / hit@k / MRR by substring-matching `evidence` in retrieved chunks, and correctness / faithfulness with an LLM judge (`JUDGE_MODEL`, defaults to `LLM_MODEL`). Both judges see the chat history for follow-ups (trusted as-is); single-turn judge prompts are unchanged from Stage 2 so old baselines stay comparable. `EvalParams` lets a run override top_k, models, prompt style, retrieval mode, query rewriting and chunk settings; `reindex=True` rebuilds the shared `chunks` table via `rag/ingest.py`. Reports are saved to `results/eval-*.json`. The web app's Evaluate tab (`/api/eval/*`) runs one eval at a time in a background thread and compares saved runs against a chosen baseline.
- **LLM** (`rag/llm.py`): OpenRouter through the `openai` SDK (`base_url=https://openrouter.ai/api/v1`), `temperature=0` for repeatable comparisons. Keep `LLM_MODEL` fixed while comparing stages.
- Embedder and LLM client are lazily created singletons (`lru_cache`); the sentence-transformers import is deferred because it's slow.

## Data

- `data/docs/`: 15 help-center articles with YAML front matter (`title`, `category`, `effective_date`, `superseded_date`, `region`, `status`). Front matter is currently embedded as plain text, not stored as metadata. The corpus contains deliberate traps (e.g. `refund-policy-2024.md` is superseded by `refund-policy-2026.md`; region-specific rules; similar error codes like ERR_4012/ERR_4013). Don't edit docs in ways that remove these traps.
- `data/eval/golden.jsonl`: 31 questions, fields `id`, `category`, `question`, `expected_answer`, `evidence` (substrings that should appear in retrieved chunks — usable for recall@k/MRR), `answerable`. Categories: simple, exact_code, vocabulary, outdated_trap, multi_hop, unanswerable, follow_up, region, comparison, step_back, partial — each maps to a Stage 1 gap.
- `results/` is gitignored (intended for eval output).

## Git

Commits are authored by the repo owner only. **Never add `Co-Authored-By: Claude` trailers, "Generated with Claude Code" lines, or any other AI attribution** to commit messages or PR descriptions. Commit in small, logical steps (one concern per commit). Never commit `.env` or secrets.
