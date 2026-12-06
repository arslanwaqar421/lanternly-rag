"""Retrieval only, no LLM. The most useful debugging tool in any RAG project.

Run:  python -m scripts.search "What does ERR_4012 mean?"
      python -m scripts.search "refund window" -k 8
      python -m scripts.search "ERR_4013" --mode vector     # compare with the Stage 1 ranking
"""
import argparse

from rag.config import settings
from rag.db import get_conn
from rag.embeddings import get_embedder
from rag.retrieve import RETRIEVAL_MODES, retrieve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=settings.top_k)
    parser.add_argument("--mode", choices=RETRIEVAL_MODES, default=settings.retrieval_mode)
    args = parser.parse_args()

    for rank, c in enumerate(retrieve(get_conn(), get_embedder(), args.query, args.k, mode=args.mode), start=1):
        preview = " ".join(c.content.split())[:220]
        # Hybrid (RRF) scores are tiny (max ~0.033) and differ in the 4th-5th decimal.
        score = f"{c.score:.5f}" if abs(c.score) < 0.1 else f"{c.score:.3f}"
        print(f"\n#{rank}  score={score}  {c.doc_path} [chunk {c.chunk_index}]")
        print(f"    {preview}...")


if __name__ == "__main__":
    main()
