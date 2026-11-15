"""Local, open-source embeddings via sentence-transformers."""
from functools import lru_cache

import numpy as np

from rag.config import settings


class Embedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # slow import, so do it lazily

        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        # normalize_embeddings=True makes every vector length 1, so
        # cosine similarity == dot product. Cheaper and the standard choice.
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    # Stage 1 note: bge models were trained with an instruction prefix for
    # *queries* ("Represent this sentence for searching relevant passages: ").
    # We deliberately skip it here and embed queries exactly like documents.
    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([query])[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder(settings.embed_model)
