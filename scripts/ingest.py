"""Load docs -> chunk -> embed -> store.   Run:  python -m scripts.ingest"""
import time

from rag.chunking import fixed_size_chunks
from rag.config import DOCS_DIR, settings
from rag.db import get_conn, reset_schema
from rag.embeddings import get_embedder


def main() -> None:
    t0 = time.time()
    embedder = get_embedder()
    print(f"Embedding model: {settings.embed_model} ({embedder.dim} dims)")

    rows = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(fixed_size_chunks(text, settings.chunk_size, settings.chunk_overlap)):
            rows.append((path.name, i, chunk))

    vectors = embedder.embed([content for _, _, content in rows])

    conn = get_conn()
    reset_schema(conn, embedder.dim)
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (doc_path, chunk_index, content, embedding) VALUES (%s, %s, %s, %s)",
            [(doc, i, content, vec) for (doc, i, content), vec in zip(rows, vectors)],
        )

    n_docs = len({doc for doc, _, _ in rows})
    print(f"Ingested {len(rows)} chunks from {n_docs} docs "
          f"(size={settings.chunk_size}, overlap={settings.chunk_overlap}) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
