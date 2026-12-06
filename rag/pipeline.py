"""The whole RAG loop: retrieve -> augment -> generate.

Both the chat CLI and (in Stage 2) the evaluation harness call `ask()`,
so whatever we measure is exactly what the user experiences.
"""
from dataclasses import dataclass, field

from rag.config import settings
from rag.db import get_conn
from rag.embeddings import get_embedder
from rag.llm import chat
from rag.retrieve import RETRIEVAL_MODES, RetrievedChunk, retrieve
from rag.rewrite import condense_query

# Two system prompts, picked with PROMPT_STYLE in .env so the Stage 1 baseline
# stays reproducible.
#
# "naive" (Stage 1): deliberately minimal. It never says to answer ONLY from the
# context and never says "I don't know", so when retrieval misses, the model
# fills the gap from its own head (invented plan tables, generic troubleshooting).
#
# "grounded" (Stage 3, one knob): answer only from the retrieved context (the
# conversation is only for understanding the question, not a source of facts);
# if the context covers part of the question, answer that part and say what the
# docs don't cover; if it covers none of it, say so and point to support instead
# of guessing; never invent plan names, error codes, numbers or settings paths.
# It still deliberately does NOT say anything about:
#   - preferring the newest policy when two docs conflict (dates / superseded docs)
#   - the user's region or plan
#   - citing sources
# Those are separate gaps with their own future stages.
PROMPTS = {
    "naive": """You are a helpful support assistant for Lanternly, a team workspace app.
Use the context below to answer the user's question.

Context:
{context}""",
    "grounded": """You are a helpful support assistant for Lanternly, a team workspace app.
Answer using ONLY the context below. Use the conversation only to understand what \
the user is asking, not as a source of facts.
If the context answers only part of the question, give that part and say what the docs \
don't cover. If it doesn't answer the question at all, say plainly that you don't know \
and suggest contacting Lanternly support. Do not guess or fill gaps with general knowledge.
Never invent plan names, error codes, prices, numbers, limits or settings paths that \
are not in the context.

Context:
{context}""",
}


@dataclass
class Answer:
    text: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    search_query: str = ""  # what retrieval actually searched (== question unless rewritten)


class RAGPipeline:
    def __init__(self, top_k: int = settings.top_k, llm_model: str | None = None,
                 prompt_style: str | None = None, retrieval_mode: str | None = None,
                 query_rewrite: bool = settings.query_rewrite):
        # Validate before opening the DB / loading the model, so a typo fails at startup.
        self.prompt_style = prompt_style or settings.prompt_style
        if self.prompt_style not in PROMPTS:
            raise ValueError(f"PROMPT_STYLE must be one of {sorted(PROMPTS)}, got {self.prompt_style!r}")
        self.system_prompt = PROMPTS[self.prompt_style]
        self.retrieval_mode = (retrieval_mode or settings.retrieval_mode).strip().lower()
        if self.retrieval_mode not in RETRIEVAL_MODES:
            raise ValueError(f"RETRIEVAL_MODE must be one of {RETRIEVAL_MODES}, got {self.retrieval_mode!r}")
        self.conn = get_conn()
        self.embedder = get_embedder()
        self.top_k = top_k
        self.llm_model = llm_model or settings.llm_model  # the eval tab can override per run
        self.query_rewrite = query_rewrite

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        history = history or []

        # 1. RETRIEVE. Stage 3: with history, an extra LLM call first rewrites a follow-up
        #    like "how do I fix it?" into a standalone query ("how do I fix ERR_4012?").
        #    With QUERY_REWRITE=false (or no history) the latest message is searched as-is.
        search_query = question
        if self.query_rewrite and history:
            search_query = condense_query(question, history, model=self.llm_model)
        chunks = retrieve(self.conn, self.embedder, search_query, self.top_k, mode=self.retrieval_mode)

        # 2. AUGMENT: paste the chunks into the system prompt.
        context = "\n\n---\n\n".join(c.content for c in chunks)
        messages = [{"role": "system", "content": self.system_prompt.format(context=context)}]
        messages += history  # the LLM sees full history; retrieval only sees it via the rewrite
        messages.append({"role": "user", "content": question})  # original wording, not the rewrite

        # 3. GENERATE
        return Answer(text=chat(messages, model=self.llm_model), chunks=chunks,
                      search_query=search_query)
