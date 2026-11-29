"""LLM / VLM provider factory (free tiers only).

Priority: Google Gemini (AI Studio free tier, multimodal) -> Groq (free tier, Llama) -> None.
When no key is configured the system still runs end-to-end using deterministic
fallbacks (rule-based parser, template summaries, keyword-routed agent).
"""
from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI = "gemini-2.5-flash"
DEFAULT_GROQ = "llama-3.3-70b-versatile"


def provider_name() -> str:
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    return "offline"


@lru_cache(maxsize=4)
def get_chat_model(temperature: float = 0.0, provider: str | None = None):
    """Return a LangChain chat model, or None when running offline."""
    provider = provider or provider_name()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI),
                                      temperature=temperature, google_api_key=key,
                                      max_retries=3, timeout=60)
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=os.getenv("GROQ_MODEL", DEFAULT_GROQ), temperature=temperature, max_retries=3)
    return None


@lru_cache(maxsize=1)
def get_vision_model():
    """Multimodal model for frame understanding (Gemini only on free tiers)."""
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_VLM_MODEL", os.getenv("GEMINI_MODEL", DEFAULT_GEMINI)),
                                  temperature=0.0, google_api_key=key, max_retries=3, timeout=90)
