"""Stage 3 retrieval: hybrid search (keyword + vector), fused with Reciprocal Rank Fusion.

Why: pure vector search is fuzzy on exact tokens. For "How do I fix error ERR_4013?"
the chunk that actually defines ERR_4013 ranked #7 by cosine similarity, outside k=4;
to the embedding model ERR_4012, ERR_4013 and ERR_4031 look almost the same.
A keyword ranking catches the exact token, and RRF merges the two rankings without
having to put cosine similarities and keyword scores on the same scale.

RETRIEVAL_MODE in .env switches it: `vector` reproduces the Stage 1 baseline exactly,
`hybrid` (default) is this stage.

What this deliberately does NOT do (yet):
  - no stored tsvector column or GIN index. `to_tsvector(content)` is computed on the
    fly for every chunk on every query. Fine for ~50 chunks (we already do exact vector
    search with no ANN index); at scale you'd add a generated `tsvector` column with a
    GIN index (and an HNSW index for the vectors). We skip it so the shared `chunks`
    table doesn't need a schema change or a re-ingest.
  - no real BM25: the keyword score is a sum of IDF weights (see `_HYBRID_SQL`), with no
    term-frequency saturation or length normalisation.
  - no metadata filters, no re-ranking, no query rewriting, no score threshold.
    Those are other stages; k is still fixed.
"""
from dataclasses import dataclass

import psycopg

from rag.config import settings
from rag.embeddings import Embedder

RETRIEVAL_MODES = ("vector", "hybrid")
RRF_K = 60        # the usual constant from the RRF paper; damps the gap between ranks 1, 2, 3...
# A chunk enters the keyword ranking only if its keyword score is at least this fraction
# of the best chunk's. Why: RRF only sees RANKS, not scores. For "ERR_4031" the defining
# chunk scores 5.28 ('err' + the rare '4031') and seven chunks score 1.77 for 'err' alone,
# yet those seven still get keyword ranks 2-8, and that rank credit pushes vector-strong
# chunks that merely mention *some* error code above the one that answers. 0.5 is a
# principled cut, not a tuned one: a chunk has to carry at least half the query's matched
# keyword evidence to count as a keyword hit. It's relative, so it adapts per query; when
# every match is equally weak (one common word) they all tie and stay in.
KEYWORD_MIN_RATIO = 0.5


@dataclass
class RetrievedChunk:
    doc_path: str
    chunk_index: int
    content: str
    # vector mode: cosine similarity, higher = more similar (roughly 0..1).
    # hybrid mode: RRF score = sum over rankings of 1 / (RRF_K + rank). Higher = better,
    #   but the scale is tiny: max is 2/61 ~ 0.033 (rank 1 in both lists), ~0.016 if a
    #   chunk is rank 1 in only one list. Only the ORDER is meaningful, not the value.
    score: float


_VECTOR_SQL = """
    SELECT doc_path, chunk_index, content,
           1 - (embedding <=> %(q_vec)s) AS score    -- <=> is cosine DISTANCE
    FROM chunks
    ORDER BY embedding <=> %(q_vec)s                  -- smallest distance first
    LIMIT %(k)s
"""

# Keyword side, and why it isn't just `ts_rank(tsv, plainto_tsquery(q))`:
#
#  * Postgres's default parser splits ERR_4013 into two tokens: 'err' and '4013'
#    (the underscore is a separator). So the code survives as the lexeme '4013',
#    which is exactly what separates ERR_4013 from ERR_4012 / ERR_4031.
#  * plainto_tsquery ANDs every word: "How do I fix error ERR_4013?" becomes
#    'fix' & 'error' & 'err' & '4013', and no chunk contains all four, so it matches
#    nothing. Questions contain words the answer chunk doesn't, so we need OR semantics.
#  * But with an OR query, ts_rank has no IDF: it rewards chunks that repeat the common
#    words 'err' / 'error' and ranked a chunk mentioning only ERR_4012 above the one
#    defining ERR_4013. So we score each chunk by the sum of the IDF weights of the query
#    lexemes it contains (BM25's IDF formula). Rare tokens like '4013' dominate; words
#    that are in every chunk contribute ~nothing.
#
# The query goes through the same to_tsvector('english', ...) as the chunks, so it gets
# the same stemming and stopword removal ("How do I" disappears, "inviting" -> 'invit').
# Lexemes are compared as arrays (tsvector_to_array) because that lets us see WHICH
# query terms matched, which a single `@@` can't tell us.
#
# Both rankings cover the whole table (no LIMIT): both sides already scan every chunk
# (no indexes), so a cut-off would save nothing and would silently drop chunks from
# fusion once the corpus outgrows it. The keyword list is short anyway, after the
# KEYWORD_MIN_RATIO filter. Ranks use rank(), not row_number(): chunks with equal keyword
# scores (or equal distances) share a rank, so neither gets an arbitrary edge from its
# id; the final ORDER BY still breaks remaining ties on id, so results are deterministic.
_HYBRID_SQL = """
WITH docs AS (
    SELECT id, tsvector_to_array(to_tsvector('english', content)) AS lexemes
    FROM chunks
),
terms AS (
    SELECT DISTINCT unnest(tsvector_to_array(to_tsvector('english', %(query)s))) AS term
),
idf AS (   -- BM25 idf: ln(1 + (N - df + 0.5) / (df + 0.5)), over terms that occur at all
    SELECT t.term,
           ln(1 + ((SELECT count(*) FROM docs) - count(*) + 0.5) / (count(*) + 0.5)) AS weight
    FROM terms t JOIN docs d ON t.term = ANY(d.lexemes)
    GROUP BY t.term
),
keyword AS (   -- only strong keyword hits (see KEYWORD_MIN_RATIO), ranked by summed IDF
    SELECT id, rank() OVER (ORDER BY score DESC) AS rank
    FROM (
        SELECT d.id, sum(i.weight) AS score, max(sum(i.weight)) OVER () AS top_score
        FROM docs d JOIN idf i ON i.term = ANY(d.lexemes)
        GROUP BY d.id
    ) scored
    WHERE score >= %(kw_min_ratio)s * top_score
),
vector AS (
    SELECT id, rank() OVER (ORDER BY embedding <=> %(q_vec)s) AS rank
    FROM chunks
),
fused AS (  -- Reciprocal Rank Fusion: a chunk missing from one list just gets 0 from it
    SELECT coalesce(v.id, kw.id) AS id,
           coalesce(1.0 / (%(rrf_k)s + v.rank), 0) + coalesce(1.0 / (%(rrf_k)s + kw.rank), 0) AS score
    FROM vector v FULL OUTER JOIN keyword kw ON kw.id = v.id
)
SELECT c.doc_path, c.chunk_index, c.content, f.score::float
FROM fused f JOIN chunks c ON c.id = f.id
ORDER BY f.score DESC, c.id
LIMIT %(k)s
"""


def retrieve(conn: psycopg.Connection, embedder: Embedder, query: str, k: int,
             mode: str | None = None) -> list[RetrievedChunk]:
    """Top-k chunks for `query`. `mode` is 'vector' or 'hybrid'; defaults to RETRIEVAL_MODE."""
    mode = mode or settings.retrieval_mode
    q_vec = embedder.embed_query(query)
    if mode == "vector":
        rows = conn.execute(_VECTOR_SQL, {"q_vec": q_vec, "k": k}).fetchall()
    elif mode == "hybrid":
        rows = conn.execute(_HYBRID_SQL, {"query": query, "q_vec": q_vec, "k": k,
                                          "kw_min_ratio": KEYWORD_MIN_RATIO, "rrf_k": RRF_K}).fetchall()
    else:
        raise ValueError(f"RETRIEVAL_MODE must be 'vector' or 'hybrid', got {mode!r}")
    return [RetrievedChunk(*row) for row in rows]
