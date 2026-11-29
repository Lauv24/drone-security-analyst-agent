"""Gemini VLM perceiver (free tier) via LangChain.

Key ideas
* Telemetry-aware prompting: the prompt tells the VLM *where* the drone is, the time,
  altitude and camera mode, so it can describe security-relevant context (e.g. "at the
  main gate after midnight") rather than a generic caption.
* Structured output: the VLM returns a pydantic schema (caption + objects), so its
  output plugs straight into the tracker / rule engine - no fragile free-text parsing.
* Disk cache + rate limiting: free-tier quotas are small, so every frame result is
  cached by image hash; re-runs and demos cost zero API calls.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

from ..llm import get_vision_model
from ..models import Detection, Frame
from .text_parser import parse_description

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "vlm"
PROMPT_VERSION = "v3"


class VLMObject(BaseModel):
    category: Literal["person", "vehicle", "animal", "hazard", "structure", "other"]
    label: str = Field(description="short noun: person, car, truck, van, motorcycle, dog, smoke, fire, gate ...")
    color: Optional[str] = Field(None, description="main colour, lowercase")
    make: Optional[str] = Field(None, description="vehicle make if clearly identifiable, else null")
    model: Optional[str] = Field(None, description="vehicle model if clearly identifiable, else null")
    plate: Optional[str] = Field(None, description="licence plate text if readable, else null")
    attributes: list[str] = Field(default_factory=list,
                                  description="clothing like 'dark hoodie', carried items like 'carrying bag'")
    action: Optional[str] = Field(None, description="what it is doing: walking, parked, climbing the fence ...")
    state: Optional[str] = Field(None, description="for gates/doors: open or closed")
    confidence: float = Field(0.7, ge=0, le=1)


class VLMFrameAnalysis(BaseModel):
    caption: str = Field(description="one factual sentence describing the scene for a security log")
    objects: list[VLMObject] = Field(default_factory=list)
    security_note: Optional[str] = Field(None, description="anything suspicious or unsafe, else null")


PROMPT = """You are the vision module of an autonomous security drone patrolling a private property.
Context from telemetry: time {time}, location '{zone}', altitude {alt} m, camera {camera}.
Describe ONLY what is visible in this aerial frame. List every person, vehicle, animal,
hazard (smoke/fire) and gate/door state. Do not guess makes, models or plates unless clearly
visible. Be concise and factual - your output is written into a security log."""


class GeminiPerceiver:
    name = "gemini-vlm"

    def __init__(self, rpm: int | None = None):
        self.model = get_vision_model()
        if self.model is None:
            raise RuntimeError("GOOGLE_API_KEY not set - add it to .env to use the Gemini VLM")
        self.structured = self.model.with_structured_output(VLMFrameAnalysis)
        self.min_interval = 60.0 / (rpm or int(os.getenv("GEMINI_RPM", "8")))
        self._last = 0.0
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.cache_hits = 0

    def _cache_key(self, img: bytes, frame: Frame, zone_name: str) -> str:
        h = hashlib.sha1(img)
        h.update(f"{PROMPT_VERSION}|{zone_name}|{frame.timestamp:%H:%M}".encode())
        return h.hexdigest()

    def analyse(self, frame: Frame, zone_name: str = "unknown") -> VLMFrameAnalysis:
        img = Path(frame.image_path).read_bytes()
        key = self._cache_key(img, frame, zone_name)
        cache_file = CACHE_DIR / f"{key}.json"
        if cache_file.exists():
            self.cache_hits += 1
            return VLMFrameAnalysis.model_validate_json(cache_file.read_text(encoding="utf-8"))
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        tel = frame.telemetry
        prompt = PROMPT.format(time=f"{frame.timestamp:%H:%M}", zone=zone_name, alt=tel.altitude_m,
                               camera="infrared" if tel.camera == "ir" else "RGB")
        b64 = base64.b64encode(img).decode()
        msg = {"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{b64}"},
        ]}
        self._last = time.time()
        self.calls += 1
        try:
            result = self.structured.invoke([msg])
        except Exception as e:  # quota / schema hiccup -> plain caption fallback
            raw = self.model.invoke([msg])
            text = raw.content if isinstance(raw.content, str) else json.dumps(raw.content)
            result = VLMFrameAnalysis(caption=text[:400], security_note=f"structured output failed: {e}"[:200])
        cache_file.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return result

    def perceive(self, frame: Frame, zone_name: str = "unknown") -> tuple[str, list[Detection]]:
        res = self.analyse(frame, zone_name)
        dets = [Detection(**o.model_dump()) for o in res.objects]
        if not dets and res.caption:
            dets = parse_description(res.caption)
        caption = res.caption + (f" [note: {res.security_note}]" if res.security_note else "")
        return caption, dets
