# Lanternly RAG — learning project

A support chatbot for **Lanternly**, a fictional team-workspace SaaS. We build it in stages:
start with the most naive RAG possible, measure it, then fix the gaps one at a time.

| Stage | What | Status |
|---|---|---|
| 0 | Corpus (15 help-center docs) + golden eval set (31 questions) | ✅ done |
| 1 | Naive RAG: fixed-size chunks → embeddings → top-k → LLM, plus a chat CLI | ✅ done |
| 2 | Evaluation harness: recall@k, MRR, LLM-judged correctness & faithfulness → baseline report | ✅ done |
| 3+ | Fix gaps one by one (chunking, hybrid search, re-ranking, query rewriting, prompting), re-measuring each time | in progress |
| app | FastAPI app + minimal in-app chat UI (`app/`) | ✅ done |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Docker. uv installs Python 3.12 for you (pinned in `.python-version`).

```bash
# 1. Database (Postgres 17 + pgvector), exposed on localhost:5433
docker compose up -d

# 2. Python environment (creates .venv from uv.lock; CPU-only torch on Linux/Windows)
uv sync

# 3. Config
cp .env.example .env                 # then put your OpenRouter key in .env
                                     # and check LLM_MODEL is a slug listed on openrouter.ai/models

# 4. Index the docs (first run downloads the embedding model, ~130 MB)
uv run python -m scripts.ingest

# 5. Use it
uv run python -m scripts.search "What does ERR_4012 mean?"   # retrieval only, no LLM, free
uv run python -m scripts.evaluate                            # score the golden set -> results/ (or use the Evaluate tab)
                                                             # metrics explained: docs/eval-metrics.md
uv run python -m scripts.chat --show-chunks                  # the chatbot (CLI)
uv run fastapi dev                                           # web UI at http://127.0.0.1:8000, API docs at /docs
```

Add a dependency with `uv add <pkg>` (never pip); it updates `pyproject.toml` and `uv.lock`.

## Project layout

```
data/docs/            15 markdown help-center articles (with deliberate traps, see below)
data/eval/golden.jsonl 31 questions: expected answer, evidence snippets, category
rag/config.py         settings from .env, one knob per experiment
rag/chunking.py       fixed-size character chunking (naive on purpose)
rag/embeddings.py     local sentence-transformers model (bge-small-en-v1.5)
rag/db.py             Postgres schema: one `chunks` table with a vector column
rag/retrieve.py       top-k cosine search in SQL
rag/llm.py            OpenRouter via the openai SDK
rag/pipeline.py       retrieve → augment → generate (used by chat AND by the eval)
scripts/ingest.py     docs → chunks → vectors → Postgres
scripts/search.py     debug retrieval without an LLM
scripts/chat.py       interactive chatbot
app/main.py           FastAPI: POST /api/chat, GET /api/search, GET /api/health, serves the UI at /
app/static/index.html single-file chat UI (vanilla JS, no build step)
```

## How Stage 1 works

```
ingest:  .md file ──► 500-char windows (50 overlap) ──► bge-small ──► chunks table
ask:     question ──► embed ──► ORDER BY embedding <=> q LIMIT 4 ──► prompt + chunks ──► LLM
```

## The gaps we left in on purpose

Every one of these maps to a category in `golden.jsonl`, so the Stage 2 report will show its cost.
Each Stage 3 fix sits behind a `.env` knob, so setting the knob back reproduces the Stage 1 baseline.

| Gap in Stage 1 | Where it lives | Eval category that should expose it | Fixed by |
|---|---|---|---|
| Chunks cut mid-word / mid-table, ignore headings | `chunking.py` | comparison, multi_hop | `CHUNK_STRATEGY=markdown` (re-ingest; compare at k=8, see `chunking.py`) |
| Pure vector search: weak on exact tokens like `ERR_4013` | `retrieve.py` | exact_code | `RETRIEVAL_MODE=hybrid` |
| Old 2024 refund policy sits next to the 2026 one, no metadata to tell them apart | `ingest.py` | outdated_trap, region | |
| Only the latest message is searched; chat history is ignored | `pipeline.py` | follow_up | `QUERY_REWRITE=true` |
| Prompt never says "only use the context" or "say you don't know" | `pipeline.py` | unanswerable, partial | `PROMPT_STYLE=grounded` |
| Fixed k=4, no re-ranking, no similarity threshold | `pipeline.py` | multi_hop, step_back | |
| bge query instruction prefix skipped | `embeddings.py` | everything, slightly | |

## Before Stage 2: get a feel for the failures

Write down your prediction *before* running each one.

1. `uv run python -m scripts.search "ERR_4013"`: is the right section #1? Does ERR_4012 outrank it?
2. In chat with `--show-chunks`, ask **"How long do refunds take?"**. Which refund policy doc(s) come back: 2026, 2024, or both? Which number does the bot give?
3. Ask **"What does ERR_4012 mean?"**, then **"How do I fix it?"**. Look at what was retrieved for the second question.
4. Ask **"Who is the CEO of Lanternly?"** (not in the docs). Does it admit that, or invent someone?
5. Set `CHUNK_SIZE=200` in `.env`, re-run `uv run python -m scripts.ingest`, and repeat question 2. Then try `CHUNK_SIZE=1500`. What changes?
