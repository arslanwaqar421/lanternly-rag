"""The whole Stage 1 RAG loop: retrieve -> augment -> generate.

Both the chat CLI and (in Stage 2) the evaluation harness call `ask()`,
so whatever we measure is exactly what the user experiences.
"""
from dataclasses import dataclass, field

from rag.config import settings
from rag.db import get_conn
from rag.embeddings import get_embedder
from rag.llm import chat
from rag.retrieve import RetrievedChunk, retrieve

# Deliberately minimal. Notice what it does NOT say:
#   - nothing about answering ONLY from the context
#   - nothing about saying "I don't know"
#   - nothing about citing sources or preferring current policies
SYSTEM_PROMPT = """You are a helpful support assistant for Lanternly, a team workspace app.
Use the context below to answer the user's question.

Context:
{context}"""


@dataclass
class Answer:
    text: str
    chunks: list[RetrievedChunk] = field(default_factory=list)


class RAGPipeline:
    def __init__(self, top_k: int = settings.top_k, llm_model: str | None = None):
        self.conn = get_conn()
        self.embedder = get_embedder()
        self.top_k = top_k
        self.llm_model = llm_model or settings.llm_model  # the eval tab can override per run

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        history = history or []

        # 1. RETRIEVE. Naive: only the latest message is searched. Chat history
        #    is ignored, so a follow-up like "how do I fix it?" searches for... "it".
        chunks = retrieve(self.conn, self.embedder, question, self.top_k)

        # 2. AUGMENT: paste the chunks into the system prompt.
        context = "\n\n---\n\n".join(c.content for c in chunks)
        messages = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
        messages += history  # the LLM sees history, even though retrieval didn't
        messages.append({"role": "user", "content": question})

        # 3. GENERATE
        return Answer(text=chat(messages, model=self.llm_model), chunks=chunks)
