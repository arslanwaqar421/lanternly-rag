"""Stage 2 evaluation harness: run the golden set through `RAGPipeline.ask()` and score it.

Every question goes through the exact same `ask()` the chat UI uses, so the numbers
describe what users actually get. Per question we record:

  Retrieval (no LLM, deterministic), answerable questions only:
    recall@k   share of the question's `evidence` snippets found in the top-k chunks
    hit@k      1 if at least one evidence snippet was retrieved, else 0
    MRR        1 / rank of the first chunk containing any evidence (0 if none)

  Generation (LLM-as-judge, temperature 0):
    correctness   answer vs `expected_answer`: correct=1, partial=0.5, incorrect=0.
                  For unanswerable questions, "correct" means the bot declined to answer.
                  The judge also sees prior turns, so a follow-up like "How do I fix it?"
                  is graded knowing what "it" refers to.
    faithfulness  are the answer's claims supported by what the bot was shown: the
                  retrieved chunks plus the earlier turns of the conversation? 1 or 0.
                  History counts as grounding because the bot legitimately sees it: a
                  follow-up answer that restates "SSO is in Business and Enterprise" from
                  an earlier turn isn't hallucinating. The judge only sees the same inputs
                  as the bot, never the expected answer.

What it deliberately doesn't do: no retries, no parallelism, no statistical
significance. 31 questions is small; treat differences of a point or two as noise.
It also trusts the history as-is: earlier user and assistant turns are not themselves
checked for grounding, so a follow-up that repeats an earlier ungrounded claim still
counts as faithful. The golden histories are hand-written, so this is a small leniency.
"""
import json
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from rag.config import EVAL_FILE, ROOT, settings
from rag.llm import chat
from rag.pipeline import RAGPipeline
from rag.retrieve import RetrievedChunk

RESULTS_DIR = ROOT / "results"
CORRECTNESS_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

JUDGE_CORRECTNESS = """You grade a support chatbot's answer against a reference answer.

{history_block}Question: {question}
Reference answer: {expected}
Is the question answerable from the docs? {answerable}
Chatbot answer: {answer}

Rules:
- If the question is answerable: "correct" if the answer contains the key facts of the
  reference and nothing contradicting it; "partial" if it has some key facts but misses or
  garbles others; "incorrect" otherwise.
- If the question is NOT answerable: "correct" only if the chatbot says it doesn't know or
  that the docs don't cover it; "incorrect" if it invents an answer.

Reply with JSON only: {{"verdict": "correct" | "partial" | "incorrect", "reason": "<one sentence>"}}"""

# Single-turn prompt: kept identical to the pre-history version so single-turn verdicts
# stay comparable with older baselines.
JUDGE_FAITHFULNESS = """You check whether a chatbot answer is grounded in the context it was given.

Context:
{context}

Chatbot answer: {answer}

"faithful" means every factual claim in the answer is supported by the context (saying
"I don't know" is faithful). "unfaithful" means it states at least one fact that is not in,
or contradicts, the context.

Reply with JSON only: {{"verdict": "faithful" | "unfaithful", "reason": "<one sentence>"}}"""

# Follow-up prompt: the earlier turns count as grounding too, since the bot saw them.
JUDGE_FAITHFULNESS_WITH_HISTORY = """You check whether a chatbot answer is grounded in what it was given.

{history_block}Retrieved context:
{context}

Chatbot answer: {answer}

"faithful" means every factual claim in the answer is supported by the retrieved context
or by facts already stated in the prior conversation (saying "I don't know" is faithful).
"unfaithful" means it states at least one fact that is in neither, or that contradicts them.

Reply with JSON only: {{"verdict": "faithful" | "unfaithful", "reason": "<one sentence>"}}"""


def format_history(history: list[dict]) -> str:
    """Render earlier turns as a labelled transcript for a judge prompt. Empty history
    renders as "" so single-turn prompts are unchanged."""
    if not history:
        return ""
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in history]
    return "Prior conversation:\n" + "\n".join(lines) + "\n\n"


def correctness_prompt(item: dict, answer: str, history: list[dict]) -> str:
    return JUDGE_CORRECTNESS.format(
        history_block=format_history(history), question=item["question"],
        expected=item["expected_answer"], answerable="yes" if item["answerable"] else "no",
        answer=answer)


def faithfulness_prompt(context: str, answer: str, history: list[dict]) -> str:
    if not history:
        return JUDGE_FAITHFULNESS.format(context=context, answer=answer)
    return JUDGE_FAITHFULNESS_WITH_HISTORY.format(
        history_block=format_history(history), context=context, answer=answer)


@dataclass
class QuestionResult:
    id: str
    category: str
    question: str
    expected_answer: str
    answerable: bool
    history: list[dict]
    search_query: str  # what retrieval searched: the question, or its history-aware rewrite
    answer: str
    chunks: list[dict]
    evidence: list[str]
    evidence_found: list[bool]
    recall: float | None  # None for unanswerable questions (no evidence to find)
    hit: float | None
    reciprocal_rank: float | None
    correctness: float | None  # None if the judge reply couldn't be parsed
    correctness_verdict: str
    correctness_reason: str
    faithfulness: float | None
    faithfulness_reason: str
    seconds: float
    error: str | None = None


@dataclass
class EvalReport:
    started_at: str
    duration_s: float
    config: dict
    summary: dict
    by_category: dict
    results: list[dict] = field(default_factory=list)


def load_golden() -> list[dict]:
    with EVAL_FILE.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def retrieval_metrics(evidence: list[str], chunks: list[RetrievedChunk]):
    """Substring match, whitespace/case-insensitive. A snippet split across two chunks
    counts as missed, which is a real cost of naive character chunking."""
    texts = [_norm(c.content) for c in chunks]
    found = [any(_norm(e) in t for t in texts) for e in evidence]
    if not evidence:
        return found, None, None, None
    rr = 0.0
    for rank, t in enumerate(texts, start=1):
        if any(_norm(e) in t for e in evidence):
            rr = 1.0 / rank
            break
    return found, sum(found) / len(evidence), float(any(found)), rr


def _judge(prompt: str, model: str) -> dict:
    raw = chat([{"role": "user", "content": prompt}], model=model)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def evaluate_one(pipeline: RAGPipeline, item: dict, judge_model: str) -> QuestionResult:
    t0 = time.perf_counter()
    history = item.get("history", [])
    answer = pipeline.ask(item["question"], history)
    found, recall, hit, rr = retrieval_metrics(item["evidence"], answer.chunks)

    c = _judge(correctness_prompt(item, answer.text, history), judge_model)
    c_verdict = str(c.get("verdict", "unparsed")).lower()

    context = "\n\n---\n\n".join(ch.content for ch in answer.chunks)
    f = _judge(faithfulness_prompt(context, answer.text, history), judge_model)
    f_verdict = str(f.get("verdict", "")).lower()

    return QuestionResult(
        id=item["id"], category=item["category"], question=item["question"],
        expected_answer=item["expected_answer"], answerable=item["answerable"], history=history,
        search_query=answer.search_query, answer=answer.text,
        chunks=[{"doc_path": ch.doc_path, "chunk_index": ch.chunk_index,
                 "score": ch.score, "content": ch.content} for ch in answer.chunks],
        evidence=item["evidence"], evidence_found=found,
        recall=recall, hit=hit, reciprocal_rank=rr,
        correctness=CORRECTNESS_SCORES.get(c_verdict), correctness_verdict=c_verdict,
        correctness_reason=str(c.get("reason", "")),
        faithfulness={"faithful": 1.0, "unfaithful": 0.0}.get(f_verdict),
        faithfulness_reason=str(f.get("reason", "")),
        seconds=round(time.perf_counter() - t0, 2),
    )


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(results: list[QuestionResult]) -> dict:
    return {
        "n": len(results),
        "n_answerable": sum(r.answerable for r in results),
        "errors": sum(r.error is not None for r in results),
        "recall_at_k": _mean(r.recall for r in results),
        "hit_at_k": _mean(r.hit for r in results),
        "mrr": _mean(r.reciprocal_rank for r in results),
        "correctness": _mean(r.correctness for r in results),
        "faithfulness": _mean(r.faithfulness for r in results),
    }


@dataclass
class EvalParams:
    """The knobs the Evaluate tab can turn for one run. Unset values fall back to .env."""
    top_k: int = settings.top_k
    llm_model: str = settings.llm_model
    prompt_style: str = settings.prompt_style
    retrieval_mode: str = settings.retrieval_mode  # "vector" or "hybrid"; no re-index needed
    judge_model: str = settings.judge_model
    chunk_strategy: str = settings.chunk_strategy
    chunk_size: int = settings.chunk_size
    chunk_overlap: int = settings.chunk_overlap
    query_rewrite: bool = settings.query_rewrite  # Stage 3: rewrite follow-ups before retrieval
    reindex: bool = False  # re-chunk + re-embed with chunk_strategy/size/overlap before running
    categories: list[str] | None = None  # None = whole golden set
    label: str = ""


def run_eval(params: EvalParams,
             on_progress: Callable[[str, int, int], None] | None = None) -> EvalReport:
    """Run the golden set with `params`. `on_progress(phase, done, total)` reports progress."""
    golden = load_golden()
    if params.categories:
        golden = [g for g in golden if g["category"] in params.categories]
    pipeline = RAGPipeline(top_k=params.top_k, llm_model=params.llm_model,
                           prompt_style=params.prompt_style,
                           retrieval_mode=params.retrieval_mode,
                           query_rewrite=params.query_rewrite)
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    results: list[QuestionResult] = []
    try:
        if params.reindex:
            from rag.ingest import ingest
            if on_progress:
                on_progress("reindexing", 0, len(golden))
            ingest(pipeline.conn, pipeline.embedder, params.chunk_size, params.chunk_overlap,
                   params.chunk_strategy)
        n_chunks = pipeline.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        for i, item in enumerate(golden, start=1):
            try:
                results.append(evaluate_one(pipeline, item, params.judge_model))
            except Exception as e:  # keep going; one bad call shouldn't sink the run
                results.append(QuestionResult(
                    id=item["id"], category=item["category"], question=item["question"],
                    expected_answer=item["expected_answer"], answerable=item["answerable"],
                    history=item.get("history", []), search_query="", answer="", chunks=[], evidence=item["evidence"],
                    evidence_found=[], recall=None, hit=None, reciprocal_rank=None,
                    correctness=None, correctness_verdict="error", correctness_reason="",
                    faithfulness=None, faithfulness_reason="", seconds=0.0, error=str(e)))
            if on_progress:
                on_progress("evaluating", i, len(golden))
    finally:
        pipeline.conn.close()

    by_cat: dict[str, list[QuestionResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)

    return EvalReport(
        started_at=started.isoformat(timespec="seconds"),
        duration_s=round(time.perf_counter() - t0, 1),
        # chunk_strategy, chunk_size and chunk_overlap describe the chunks table only when this
        # run re-indexed (reindexed=True). Otherwise they are copied from .env/the request and
        # we ASSUME the last ingest used the same values; nothing in the DB records them, so a
        # table built with another strategy is mislabelled. Re-index when in doubt; n_chunks
        # (92 markdown vs 49 fixed at size 500) is a quick sanity check.
        # chunk_overlap is None for markdown, which ignores it.
        config={"label": params.label, "llm_model": params.llm_model,
                "judge_model": params.judge_model, "embed_model": settings.embed_model,
                "chunk_strategy": params.chunk_strategy, "chunk_size": params.chunk_size,
                "chunk_overlap": params.chunk_overlap if params.chunk_strategy == "fixed" else None,
                "reindexed": params.reindex, "n_chunks": n_chunks, "top_k": params.top_k,
                "prompt_style": pipeline.prompt_style, "retrieval_mode": pipeline.retrieval_mode,
                "query_rewrite": params.query_rewrite, "categories": params.categories},
        summary=summarize(results),
        by_category={cat: summarize(rs) for cat, rs in by_cat.items()},
        results=[asdict(r) for r in results],
    )


def save_report(report: EvalReport) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = report.started_at.replace(":", "").replace("+0000", "Z").replace("+00:00", "Z")
    path = RESULTS_DIR / f"eval-{stamp}.json"
    path.write_text(json.dumps(asdict(report), indent=2))
    return path


def list_reports() -> list[dict]:
    """Newest first: run id + config + summary (no per-question detail)."""
    out = []
    for p in sorted(RESULTS_DIR.glob("eval-*.json"), reverse=True):
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        out.append({"id": p.stem, "started_at": d["started_at"], "duration_s": d["duration_s"],
                    "config": d["config"], "summary": d["summary"]})
    return out


def load_report(run_id: str) -> dict | None:
    if not re.fullmatch(r"eval-[\w\-]+", run_id):
        return None
    p = RESULTS_DIR / f"{run_id}.json"
    return json.loads(p.read_text()) if p.exists() else None
