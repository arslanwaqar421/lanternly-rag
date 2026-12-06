"""Run the golden set and save a report to results/.   Run:  python -m scripts.evaluate

Same harness the web app's Evaluate tab uses. Flags override .env for this run only:
    python -m scripts.evaluate -k 8 --label "k=8"
    python -m scripts.evaluate --retrieval-mode vector --label "vector baseline"
    python -m scripts.evaluate --chunk-size 800 --chunk-overlap 100 --reindex
    python -m scripts.evaluate --chunk-strategy fixed --reindex --label "stage1 chunks"
"""
import argparse

from rag.chunking import STRATEGIES
from rag.config import settings
from rag.evaluate import EvalParams, run_eval, save_report
from rag.retrieve import RETRIEVAL_MODES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", "--top-k", type=int, default=settings.top_k)
    ap.add_argument("--llm-model", default=settings.llm_model)
    ap.add_argument("--prompt-style", choices=["naive", "grounded"], default=settings.prompt_style)
    ap.add_argument("--retrieval-mode", choices=RETRIEVAL_MODES, default=settings.retrieval_mode)
    ap.add_argument("--judge-model", default=settings.judge_model)
    ap.add_argument("--chunk-strategy", choices=STRATEGIES, default=settings.chunk_strategy)
    ap.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    ap.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    ap.add_argument("--query-rewrite", action=argparse.BooleanOptionalAction, default=settings.query_rewrite,
                    help="rewrite follow-ups into standalone queries before retrieval (QUERY_REWRITE)")
    ap.add_argument("--reindex", action="store_true", help="re-chunk + re-embed before running")
    ap.add_argument("--category", action="append", help="only these categories (repeatable)")
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    params = EvalParams(top_k=a.top_k, llm_model=a.llm_model, prompt_style=a.prompt_style,
                        retrieval_mode=a.retrieval_mode,
                        judge_model=a.judge_model,
                        chunk_strategy=a.chunk_strategy,
                        chunk_size=a.chunk_size, chunk_overlap=a.chunk_overlap,
                        query_rewrite=a.query_rewrite, reindex=a.reindex, categories=a.category, label=a.label)
    report = run_eval(params, lambda phase, done, total: print(f"\r{phase} {done}/{total}", end="", flush=True))
    print()
    path = save_report(report)

    def fmt(v):
        return "  -  " if v is None else f"{v:.3f}"

    cols = ["recall_at_k", "hit_at_k", "mrr", "correctness", "faithfulness"]
    print(f"{'category':<14}{'n':>4}  " + "  ".join(f"{c:>12}" for c in cols))
    rows = sorted(report.by_category.items()) + [("ALL", report.summary)]
    for cat, s in rows:
        print(f"{cat:<14}{s['n']:>4}  " + "  ".join(f"{fmt(s[c]):>12}" for c in cols))
    print(f"\nSaved {path} ({report.duration_s}s)")


if __name__ == "__main__":
    main()
