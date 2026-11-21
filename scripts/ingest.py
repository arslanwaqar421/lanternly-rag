"""Load docs -> chunk -> embed -> store.   Run:  python -m scripts.ingest"""
import time

from rag.config import settings
from rag.db import get_conn
from rag.embeddings import get_embedder
from rag.ingest import ingest


def main() -> None:
    t0 = time.time()
    embedder = get_embedder()
    print(f"Embedding model: {settings.embed_model} ({embedder.dim} dims)")
    n_chunks, n_docs = ingest(get_conn(), embedder, settings.chunk_size, settings.chunk_overlap)
    print(f"Ingested {n_chunks} chunks from {n_docs} docs "
          f"(size={settings.chunk_size}, overlap={settings.chunk_overlap}) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
