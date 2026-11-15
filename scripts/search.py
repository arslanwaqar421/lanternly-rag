"""Retrieval only, no LLM. The most useful debugging tool in any RAG project.

Run:  python -m scripts.search "What does ERR_4012 mean?"
      python -m scripts.search "refund window" -k 8
"""
import argparse

from rag.config import settings
from rag.db import get_conn
from rag.embeddings import get_embedder
from rag.retrieve import retrieve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=settings.top_k)
    args = parser.parse_args()

    for rank, c in enumerate(retrieve(get_conn(), get_embedder(), args.query, args.k), start=1):
        preview = " ".join(c.content.split())[:220]
        print(f"\n#{rank}  score={c.score:.3f}  {c.doc_path} [chunk {c.chunk_index}]")
        print(f"    {preview}...")


if __name__ == "__main__":
    main()
