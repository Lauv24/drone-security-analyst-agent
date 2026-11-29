"""Probe which Gemini models respond on this key (free tier availability changes often)."""
import os
import sys
import time

from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"),
                      http_options=genai.types.HttpOptions(timeout=30_000))   # ms
models = sys.argv[1:] or ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
for m in models:
    t0 = time.time()
    try:
        r = client.models.generate_content(model=m, contents="Reply with exactly: OK")
        print(f"{m:28s} OK   {time.time() - t0:5.1f}s  -> {r.text.strip()[:20]}")
    except Exception as e:
        print(f"{m:28s} FAIL {time.time() - t0:5.1f}s  -> {type(e).__name__}: {str(e)[:120]}")
