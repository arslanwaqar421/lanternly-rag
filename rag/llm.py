"""OpenRouter speaks the OpenAI API, so we use the openai SDK with a different base_url."""
from functools import lru_cache

from openai import OpenAI

from rag.config import settings


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    if not settings.openrouter_api_key or settings.openrouter_api_key.startswith("sk-or-v1-your"):
        raise RuntimeError("Set OPENROUTER_API_KEY in your .env file (see .env.example).")
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=settings.openrouter_api_key,
        default_headers={"X-Title": "lanternly-rag"},  # optional: names your app in OpenRouter's dashboard
    )


def chat(messages: list[dict], model: str | None = None, temperature: float = 0.0) -> str:
    # temperature=0 keeps answers as repeatable as possible, which matters
    # when we compare eval scores between stages.
    resp = get_client().chat.completions.create(
        model=model or settings.llm_model,
        messages=messages,
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()
