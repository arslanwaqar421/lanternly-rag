"""Stage 1 retrieval: plain top-k by cosine similarity. Nothing else."""
from dataclasses import dataclass

import psycopg

from rag.embeddings import Embedder


@dataclass
class RetrievedChunk:
    doc_path: str
    chunk_index: int
    content: str
    score: float  # cosine similarity, higher = more similar


def retrieve(conn: psycopg.Connection, embedder: Embedder, query: str, k: int) -> list[RetrievedChunk]:
    q_vec = embedder.embed_query(query)
    rows = conn.execute(
        """
        SELECT doc_path, chunk_index, content,
               1 - (embedding <=> %s) AS score    -- <=> is cosine DISTANCE
        FROM chunks
        ORDER BY embedding <=> %s                  -- smallest distance first
        LIMIT %s
        """,
        (q_vec, q_vec, k),
    ).fetchall()
    return [RetrievedChunk(*row) for row in rows]
