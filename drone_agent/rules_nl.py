"""Natural-language rule authoring + backtesting.

Property owners should not edit YAML. They type: "alert me if anyone is in the backyard
after 10 pm" -> the LLM produces a RuleSpec (validated by pydantic, so it cannot inject
arbitrary logic) -> we BACKTEST it against the already-indexed day to show how many
alerts it would have produced before it goes live. This turns rule tuning into a
data-driven loop and avoids alert fatigue.
"""
from __future__ import annotations

import json
import re

import yaml

from .index import FrameIndex
from .llm import get_structured_model
from .models import Detection, Observation
from .rules import RuleEngine, RuleSpec, WhenSpec
from .site import Site

PROMPT = """Convert the property owner's request into ONE security rule for a patrol drone.
Valid zone ids: {zones}
Categories: person, vehicle, animal, hazard, structure. Labels examples: car, truck, van, motorcycle, dog, smoke, fire, gate.
Use time_window ["HH:MM","HH:MM"] (24h, may wrap midnight) when a time is mentioned.
min_dwell_minutes for "loitering/staying", min_visits for "more than N times", known=false for "unknown/stranger".
Message may use {{name}} {{zone_name}} {{time}} {{visits}} {{dwell_min}}.
Request: "{text}"
"""


def rule_from_text(text: str, site: Site) -> RuleSpec:
    structured = get_structured_model(RuleSpec)  # falls back through the provider chain
    zones = ", ".join(z.id for z in site.zones)
    if structured is not None:
        try:
            rule = structured.invoke(PROMPT.format(zones=zones, text=text))
            if rule.when is None and rule.telemetry is None:
                raise ValueError("empty rule")
            return rule
        except Exception as e:
            print(f"[rules_nl] LLM rule generation failed ({e.__class__.__name__}); using heuristic parser")
    return _heuristic_rule(text, site)


def _heuristic_rule(text: str, site: Site) -> RuleSpec:
    """Offline fallback: keyword-based rule extraction."""
    t = text.lower()
    w = WhenSpec()
    if re.search(r"\b(anyone|person|people|someone|stranger|man|woman)\b", t):
        w.categories = ["person"]
    elif re.search(r"\b(vehicle|car|truck|van|bike|motorcycle)\b", t):
        w.categories = ["vehicle"]
        lab = re.search(r"\b(car|truck|van|motorcycle)\b", t)
        if lab:
            w.labels = [lab.group(1)]
    elif re.search(r"\b(dog|animal|cat)\b", t):
        w.categories = ["animal"]
    zones = [z.id for z in site.zones if z.name in t or z.id.replace("_", " ") in t or z.id in t]
    if zones:
        w.zones = zones
    after = re.search(r"after\s+(\d{1,2})(?::(\d{2}))?\s*(pm|am)?", t)
    if after:
        h = int(after.group(1)) % 12 + (12 if after.group(3) == "pm" else 0)
        w.time_window = [f"{h:02d}:{after.group(2) or '00'}", "06:00"]
    if "night" in t and not w.time_window:
        w.time_window = ["22:00", "06:00"]
    m = re.search(r"more than (\d+)|(\d+)\s*times", t)
    if m:
        w.min_visits = int(m.group(1) or m.group(2)) + (1 if m.group(1) else 0)
    m = re.search(r"(\d+)\s*min", t)
    if m and ("loiter" in t or "stay" in t or "longer" in t):
        w.min_dwell_minutes = float(m.group(1))
    if any(k in t for k in ("unknown", "stranger", "unrecognised", "unrecognized")):
        w.known = False
    rid = "custom_" + "_".join(re.findall(r"[a-z]+", t)[:4])
    return RuleSpec(id=rid, severity="high" if "night" in t or w.time_window else "medium",
                    description=text, when=w, message="{name} at {zone_name}, {time} (custom rule)",
                    recommendation="Review live feed.")


def backtest(rule: RuleSpec, index: FrameIndex, site: Site) -> list[dict]:
    """Replay indexed detections through a fresh engine containing only this rule."""
    eng = RuleEngine([rule], site)
    hits = []
    cur = index.db.execute("SELECT frame_id, ts, zone, category, label, color, make, model, plate, attributes, action, "
                           "state, confidence, track_id, visit_no, dwell_s, known, known_name, name FROM detections ORDER BY ts_epoch")
    from datetime import datetime
    for r in cur.fetchall():
        det = Detection(category=r[3], label=r[4], color=r[5], make=r[6], model=r[7], plate=r[8],
                        attributes=json.loads(r[9] or "[]"), action=r[10], state=r[11], confidence=r[12] or 0.8)
        o = Observation(frame_id=r[0], timestamp=datetime.fromisoformat(r[1]), zone=r[2], zone_name=site.zone_name(r[2]),
                        detection=det, track_id=r[13], name=r[18], visit_no=r[14], dwell_s=r[15],
                        known=bool(r[16]), known_name=r[17])
        for a in eng.evaluate_observation(o):
            hits.append({"time": f"{a.timestamp:%H:%M}", "message": a.message, "frame_id": a.frame_id})
    return hits


def rule_to_yaml(rule: RuleSpec) -> str:
    return yaml.safe_dump([rule.model_dump(exclude_none=True, exclude_defaults=False)], sort_keys=False)
