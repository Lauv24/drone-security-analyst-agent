"""Provider fallback chain (Gemini -> Groq -> FreeLLMAPI / OmniRoute). Offline: no network calls."""
import json

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import drone_agent.llm as llm

KEYS = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "LLM_FALLBACKS", "FREELLMAPI_KEY", "FREELLMAPI_URL",
        "OMNIROUTE_API_KEY", "OMNIROUTE_URL", "OMNIROUTE_MODEL", "FREELLMAPI_MODEL")
_REAL_CHAT_MODEL = llm._chat_model  # some tests patch it; clear the real cache either way


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path))  # no FreeLLMAPI desktop config
    _REAL_CHAT_MODEL.cache_clear()
    yield
    _REAL_CHAT_MODEL.cache_clear()


def test_chain_order_from_keys(monkeypatch):
    assert llm.chain_names() == [] and llm.provider_chain() == "offline" and llm.get_chat_model() is None
    monkeypatch.setenv("LLM_FALLBACKS", "freellmapi, omniroute")
    monkeypatch.setenv("OMNIROUTE_API_KEY", "o")
    assert llm.chain_names() == ["omniroute"]            # freellmapi skipped: no key
    monkeypatch.setenv("FREELLMAPI_KEY", "f")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    assert llm.chain_names() == ["gemini", "groq", "freellmapi", "omniroute"]
    assert llm.provider_name() == "gemini"
    assert llm.provider_chain() == "gemini -> groq -> freellmapi -> omniroute"


def test_router_settings(monkeypatch, tmp_path):
    (tmp_path / "FreeLLMAPI").mkdir()
    (tmp_path / "FreeLLMAPI" / "config.json").write_text(json.dumps({"port": 31415}))
    monkeypatch.setenv("FREELLMAPI_KEY", "f")
    assert llm.router_settings("freellmapi") == ("http://127.0.0.1:31415/v1", "f", "auto")
    monkeypatch.setenv("OMNIROUTE_API_KEY", "o")
    assert llm.router_settings("omniroute") == ("http://127.0.0.1:20128/v1", "o", "auto/best-coding")
    with pytest.raises(ValueError):
        llm.router_settings("nope")


def test_router_models_are_openai_clients(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACKS", "omniroute")
    monkeypatch.setenv("OMNIROUTE_API_KEY", "o")
    (model,) = llm.get_chat_models()
    assert type(model).__name__ == "ChatOpenAI"
    assert model.model_name == "auto/best-coding"
    assert str(model.openai_api_base).startswith("http://127.0.0.1:20128")


class _Boom(GenericFakeChatModel):
    def _generate(self, *a, **k):
        raise RuntimeError("429 rate limited")


def test_with_fallbacks_moves_to_next_model(monkeypatch):
    broken = _Boom(messages=iter([]))
    backup = GenericFakeChatModel(messages=iter([AIMessage("from the backup")]))
    monkeypatch.setattr(llm, "chain_names", lambda: ["gemini", "omniroute"])
    monkeypatch.setattr(llm, "_chat_model", lambda t, name: broken if name == "gemini" else backup)
    chained = llm.get_chat_model()
    assert llm.msg_text(chained.invoke("hi")) == "from the backup"


def test_agent_uses_fallback_middleware(monkeypatch, index):
    """The tool-calling agent keeps answering when its first model fails."""
    from drone_agent.agent import SecurityAgent
    from drone_agent.embeddings import HashEmbedder

    class ToolFake(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):  # the agent binds tools; the fake just ignores them
            return self

    class ToolBoom(ToolFake):
        def _generate(self, *a, **k):
            raise RuntimeError("503 overloaded")

    backup = ToolFake(messages=iter([AIMessage("3 vehicles were seen at the gate today.")]))
    monkeypatch.setattr("drone_agent.agent.get_chat_models", lambda: [ToolBoom(messages=iter([])), backup])
    monkeypatch.setattr("drone_agent.agent.provider_chain", lambda: "gemini -> omniroute")
    agent = SecurityAgent(index, embedder=HashEmbedder())
    assert agent.mode == "gemini -> omniroute"
    assert agent.ask("How many vehicles at the gate?") == "3 vehicles were seen at the gate today."
