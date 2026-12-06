"""Load docs -> chunk -> embed -> store. Shared by `scripts.ingest` and the eval tab's re-index."""
from rag.chunking import chunk_text
from rag.config import DOCS_DIR
from rag.db import reset_schema
from rag.embeddings import Embedder


def ingest(conn, embedder: Embedder, chunk_size: int, chunk_overlap: int,
           chunk_strategy: str) -> tuple[int, int]:
    """Drop and rebuild the chunks table. Returns (n_chunks, n_docs)."""
    rows = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(chunk_text(text, chunk_strategy, chunk_size, chunk_overlap)):
            rows.append((path.name, i, chunk))

    vectors = embedder.embed([content for _, _, content in rows])

    reset_schema(conn, embedder.dim)
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (doc_path, chunk_index, content, embedding) VALUES (%s, %s, %s, %s)",
            [(doc, i, content, vec) for (doc, i, content), vec in zip(rows, vectors)],
        )
    return len(rows), len({doc for doc, _, _ in rows})
