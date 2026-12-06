"""Stage 3: history-aware query rewriting ("condensation") for retrieval.

A follow-up like "How do I fix it?" is meaningless to a vector search on its own:
the embedding of "it" doesn't point at ERR_4012. Before retrieving, one extra LLM call
rewrites the latest message into a standalone search query using the chat history,
e.g. "How do I fix ERR_4012 (sign-in assertion expired due to clock difference)?".

The rewritten query is used ONLY for retrieval. The answer is still generated from the
user's original wording plus the history, so this knob changes what we find, not how
we answer.

What it deliberately doesn't do:
  - no rewrite without history: a first message is searched as-is (no extra LLM call)
  - no multi-query expansion (one query in, one query out)
  - no HyDE (we don't generate a hypothetical answer to embed)
  - no keyword/synonym expansion or spelling fixes beyond what the LLM does naturally
  - no history truncation: the whole conversation goes into the prompt
"""
import re

from rag.llm import chat

REWRITE_PROMPT = """Rewrite the user's latest message into a standalone search query for a help-center search engine.

Use the conversation so far to resolve pronouns and references ("it", "that", "those", "the cheaper one")
into the specific product names, plans, error codes or topics they refer to. Keep the user's intent;
do not answer the question and do not add facts that aren't in the conversation. If the message is
already standalone, return it unchanged. Copy error codes, plan names, numbers and dates exactly as written.

Conversation so far:
{history}

Latest message: {question}

Reply with the search query only, on one line, with no quotes or preamble."""

# Things a chatty model sometimes prepends despite being told not to.
_PREAMBLE = re.compile(r"^\s*(standalone\s+)?(search\s+)?(query|rewritten query|question)\s*:\s*", re.I)
# ...and quotes it wraps the whole query in (opening -> closing).
_QUOTE_PAIRS = {'"': '"', "'": "'", "`": "`", "“": "”", "‘": "’"}


def _format_history(history: list[dict]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in history)


def _clean(raw: str) -> str:
    line = next((ln for ln in raw.splitlines() if ln.strip()), "")
    line = _PREAMBLE.sub("", line).strip()
    # Only unwrap a matching pair around the whole line, so '"Pro" plan limits' and
    # '"Pro" vs "Team"' keep their quotes (an apostrophe inside '...' is fine: "can't").
    close = _QUOTE_PAIRS.get(line[:1])
    if len(line) >= 2 and line[-1] == close and (close == "'" or close not in line[1:-1]):
        line = line[1:-1].strip()
    return line


def condense_query(question: str, history: list[dict], model: str | None = None) -> str:
    """Return a standalone version of `question` for retrieval.

    With no history there is nothing to resolve, so the question comes back unchanged
    and no LLM call is made. If the LLM returns nothing usable, fall back to the question.
    """
    if not history:
        return question
    raw = chat([{"role": "user", "content": REWRITE_PROMPT.format(
        history=_format_history(history), question=question)}], model=model)
    return _clean(raw) or question
