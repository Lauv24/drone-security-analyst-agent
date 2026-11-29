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

DEFAULT_GEMINI = "gemini-3.5-flash-lite"
DEFAULT_GROQ = "llama-3.3-70b-versatile"


def msg_text(msg) -> str:
    """Plain text of an LLM message (Gemini 3 returns a list of content blocks)."""
    c = getattr(msg, "content", msg)
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)
    return str(c)


def provider_name() -> str:
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    return "offline"


def get_chat_model(temperature: float = 0.0, provider: str | None = None):
    """Return a LangChain chat model, or None when running offline.
    Cached per provider, so a key added later (e.g. Streamlit secrets) is picked up without a restart."""
    return _chat_model(temperature, provider or provider_name())


@lru_cache(maxsize=8)
def _chat_model(temperature: float, provider: str):
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI),
                                      google_api_key=key, max_retries=2, timeout=60)
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=os.getenv("GROQ_MODEL", DEFAULT_GROQ), temperature=temperature, max_retries=3)
    return None


def get_vision_model():
    """Multimodal model for frame understanding (Gemini only on free tiers)."""
    return _vision_model(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))


@lru_cache(maxsize=2)
def _vision_model(key: str | None):
    if not key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_VLM_MODEL", os.getenv("GEMINI_MODEL", DEFAULT_GEMINI)),
                                  google_api_key=key, max_retries=2, timeout=90)
