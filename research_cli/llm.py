"""OpenAI-compatible chat client."""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from openai import APIConnectionError, OpenAI

load_dotenv()

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "llama3.2"
DEFAULT_API_KEY = "ollama"


def settings() -> tuple[str, str, str]:
    base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    api_key = os.getenv("OPENAI_API_KEY") or DEFAULT_API_KEY
    model = os.getenv("RESEARCH_MODEL", DEFAULT_MODEL)
    return base_url, api_key, model


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    base_url, api_key, _ = settings()
    return OpenAI(base_url=base_url, api_key=api_key)


def chat(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 2048,
) -> str:
    """Return assistant text for a chat completion."""
    _, _, model = settings()
    try:
        response = get_client().chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except APIConnectionError as exc:
        base, _, model_name = settings()
        raise RuntimeError(
            f"Cannot reach LLM at {base} (model={model_name}). "
            "Is Ollama running? Start it with `ollama serve`, or set OPENAI_BASE_URL."
        ) from exc
    choice = response.choices[0].message
    return (choice.content or "").strip()
