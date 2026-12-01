"""LLM / VLM provider factory (free tiers only).

Chat models form a fallback chain built from the keys you have:
    Gemini (AI Studio free tier) -> Groq (free tier) -> LLM_FALLBACKS (e.g. freellmapi,omniroute)
When a model is busy, rate-limited, down or out of quota, the next one answers. The free routers
FreeLLMAPI (https://github.com/tashfeenahmed/freellmapi) and OmniRoute
(https://github.com/cheaper-inference/OmniRoute) run on your machine and speak the OpenAI API.

Vision (frame understanding) stays on Gemini: the free routers can't be relied on for images.
When nothing is configured the system still runs end-to-end using deterministic fallbacks
(rule-based parser, template summaries, keyword-routed agent).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI = "gemini-3.5-flash-lite"
DEFAULT_GROQ = "llama-3.3-70b-versatile"

# Free OpenAI-compatible routers usable as fallbacks (LLM_FALLBACKS=freellmapi,omniroute).
ROUTERS = {
    "freellmapi": {"url": "http://localhost:3001/v1", "url_env": "FREELLMAPI_URL",
                   "key_envs": ("FREELLMAPI_KEY",), "model": "auto", "model_env": "FREELLMAPI_MODEL"},
    # auto/best-coding is OmniRoute's route that handles tool calling well
    "omniroute": {"url": "http://127.0.0.1:20128/v1", "url_env": "OMNIROUTE_URL",
                  "key_envs": ("OMNIROUTE_API_KEY",), "model": "auto/best-coding", "model_env": "OMNIROUTE_MODEL"},
}


def msg_text(msg) -> str:
    """Plain text of an LLM message (Gemini 3 returns a list of content blocks)."""
    c = getattr(msg, "content", msg)
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)
    return str(c)


def _gemini_key() -> str | None:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


def _freellmapi_desktop_port() -> int | None:
    """The FreeLLMAPI desktop app keeps its port in config.json (31415 by default)."""
    for path in (os.path.join(os.environ.get("APPDATA", ""), "FreeLLMAPI", "config.json"),
                 os.path.expanduser("~/Library/Application Support/FreeLLMAPI/config.json"),
                 os.path.expanduser("~/.config/FreeLLMAPI/config.json")):
        try:
            with open(path, encoding="utf-8") as fh:
                port = json.load(fh).get("port")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(port, int):
            return port
    return None


def router_settings(name: str) -> tuple[str, str | None, str]:
    """(base_url, api_key or None, model) for a router, read from the environment."""
    if name not in ROUTERS:
        raise ValueError(f"Unknown LLM_FALLBACKS entry {name!r}; choose from {', '.join(ROUTERS)}")
    r = ROUTERS[name]
    url = os.getenv(r["url_env"]) or None
    if url is None and name == "freellmapi":
        port = _freellmapi_desktop_port()
        url = f"http://127.0.0.1:{port}/v1" if port else None
    key = next((os.getenv(k) for k in r["key_envs"] if os.getenv(k)), None)
    return url or r["url"], key, os.getenv(r["model_env"]) or r["model"]


def chain_names() -> list[str]:
    """Providers in fallback order, keeping only those with a key."""
    names = []
    if _gemini_key():
        names.append("gemini")
    if os.getenv("GROQ_API_KEY"):
        names.append("groq")
    for name in (n.strip().lower() for n in os.getenv("LLM_FALLBACKS", "").split(",")):
        if name and name not in names and router_settings(name)[1]:
            names.append(name)
    return names


def provider_name() -> str:
    """The first provider in the chain, or 'offline'."""
    names = chain_names()
    return names[0] if names else "offline"


def provider_chain() -> str:
    """e.g. 'gemini -> groq -> freellmapi -> omniroute', or 'offline'."""
    return " -> ".join(chain_names()) or "offline"


def get_chat_models(temperature: float = 0.0) -> list:
    """One LangChain chat model per provider, in fallback order (empty when offline)."""
    return [_chat_model(temperature, name) for name in chain_names()]


def get_chat_model(temperature: float = 0.0, provider: str | None = None):
    """A chat model that falls back through the chain on any error, or None when offline.
    Use `provider` to get exactly one provider's model."""
    if provider:
        return _chat_model(temperature, provider)
    models = get_chat_models(temperature)
    if not models:
        return None
    return models[0] if len(models) == 1 else models[0].with_fallbacks(models[1:])


def get_structured_model(schema, temperature: float = 0.0):
    """`with_structured_output(schema)` across the chain, or None when offline.
    Routers use function calling: most free models behind them can't do strict JSON-schema output."""
    names = chain_names()
    if not names:
        return None
    runnables = []
    for name in names:
        model = _chat_model(temperature, name)
        kwargs = {"method": "function_calling"} if name in ROUTERS else {}
        runnables.append(model.with_structured_output(schema, **kwargs))
    return runnables[0] if len(runnables) == 1 else runnables[0].with_fallbacks(runnables[1:])


@lru_cache(maxsize=16)
def _chat_model(temperature: float, provider: str):
    """Cached per provider, so a key added later (e.g. Streamlit secrets) is picked up without a restart."""
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI),
                                      google_api_key=_gemini_key(), max_retries=2, timeout=60)
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=os.getenv("GROQ_MODEL", DEFAULT_GROQ), temperature=temperature, max_retries=3)
    if provider in ROUTERS:
        from langchain_openai import ChatOpenAI
        url, key, model = router_settings(provider)
        return ChatOpenAI(model=model, base_url=url, api_key=key, temperature=temperature,
                          max_retries=2, timeout=120)
    return None


def get_vision_model():
    """Multimodal model for frame understanding (Gemini only on free tiers)."""
    return _vision_model(_gemini_key())


@lru_cache(maxsize=2)
def _vision_model(key: str | None):
    if not key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_VLM_MODEL", os.getenv("GEMINI_MODEL", DEFAULT_GEMINI)),
                                  google_api_key=key, max_retries=2, timeout=90)
