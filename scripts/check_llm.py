"""Quick connectivity check for the configured free LLM provider.  python scripts/check_llm.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drone_agent.llm import get_chat_model, provider_name  # noqa: E402

print("provider:", provider_name())
llm = get_chat_model()
if llm is None:
    print("No key configured - running offline.")
    sys.exit(0)
try:
    r = llm.invoke("Reply with exactly: OK")
    print("model:", getattr(llm, "model", "?"), "| reply:", r.content if isinstance(r.content, str) else r.content)
except Exception as e:
    print("ERROR:", type(e).__name__, str(e)[:400])
    if provider_name() == "gemini":
        from google import genai
        import os
        c = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
        print("available flash models:", [m.name for m in c.models.list() if "flash" in m.name][:15])
