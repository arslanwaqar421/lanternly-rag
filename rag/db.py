"""Postgres + pgvector: one table holds every chunk and its embedding."""
import psycopg
from pgvector.psycopg import register_vector

from rag.config import settings


def get_conn() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)  # lets us pass numpy arrays straight into SQL
    return conn


def reset_schema(conn: psycopg.Connection, dim: int) -> None:
    """Drop and recreate the chunks table.

    The vector column needs a fixed dimension, which depends on the embedding
    model (bge-small = 384). Recreating on every ingest keeps things simple.
    """
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute(
        f"""
        CREATE TABLE chunks (
            id          SERIAL PRIMARY KEY,
            doc_path    TEXT NOT NULL,
            chunk_index INT  NOT NULL,
            content     TEXT NOT NULL,
            embedding   VECTOR({dim}) NOT NULL
        )
        """
    )
    # No ANN index (HNSW/IVF) yet: with ~100 chunks, exact search is instant.
    # We'll talk about indexes when they start to matter.
