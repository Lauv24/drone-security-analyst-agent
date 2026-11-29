"""Declarative YAML rule engine for security + drone-safety alerts."""
from __future__ import annotations

import operator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field

from .models import Alert, Observation, Severity, Telemetry
from .site import Site, in_window, parse_hhmm

DEFAULT_RULES = Path(__file__).resolve().parent.parent / "config" / "rules.yaml"
OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq, "!=": operator.ne}


class WhenSpec(BaseModel):
    categories: Optional[list[str]] = None
    labels: Optional[list[str]] = None
    zones: Optional[list[str]] = None
    time_window: Optional[list[str]] = Field(None, description='["HH:MM","HH:MM"], may wrap midnight')
    min_dwell_minutes: Optional[float] = None
    min_visits: Optional[int] = None
    known: Optional[bool] = None
    state: Optional[str] = None
    actions_any: Optional[list[str]] = None
    attributes_any: Optional[list[str]] = None
    colors: Optional[list[str]] = None


class TelemetrySpec(BaseModel):
    field: Literal["battery_pct", "altitude_m", "speed_mps", "outside_geofence"]
    op: Literal["<", "<=", ">", ">=", "==", "!="]
    value: Any


class RuleSpec(BaseModel):
    id: str
    severity: Severity = "medium"
    description: str = ""
    when: Optional[WhenSpec] = None
    telemetry: Optional[TelemetrySpec] = None
    message: str = "{name} at {zone_name}, {time}"
    recommendation: str = ""
    cooldown_minutes: float = 0
    enabled: bool = True


def load_rules(path: Path | str = DEFAULT_RULES) -> list[RuleSpec]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [RuleSpec.model_validate(r) for r in cfg["rules"]]


def matches(w: WhenSpec, o: Observation) -> bool:
    d = o.detection
    if w.categories and d.category not in w.categories:
        return False
    if w.labels and d.canonical_label() not in [l.lower() for l in w.labels]:
        return False
    if w.zones and o.zone not in w.zones:
        return False
    if w.time_window and not in_window(o.timestamp.time(), parse_hhmm(w.time_window[0]), parse_hhmm(w.time_window[1])):
        return False
    if w.min_dwell_minutes is not None and o.dwell_s < w.min_dwell_minutes * 60:
        return False
    if w.min_visits is not None and o.visit_no < w.min_visits:
        return False
    if w.known is not None and o.known != w.known:
        return False
    if w.state and (d.state or "").lower() != w.state.lower():
        return False
    if w.actions_any and not any(a in (d.action or "").lower() for a in w.actions_any):
        return False
    if w.attributes_any and not any(a.lower() in " ".join(d.attributes).lower() for a in w.attributes_any):
        return False
    if w.colors and (d.color or "").lower() not in w.colors:
        return False
    return True


class RuleEngine:
    def __init__(self, rules: list[RuleSpec], site: Site):
        self.rules = [r for r in rules if r.enabled]
        self.site = site
        self._fired: set[tuple] = set()
        self._last_tel: dict[str, datetime] = {}
        self._n = 0

    def _alert(self, r: RuleSpec, ts: datetime, zone: str | None, ctx: dict, frame_id=None, track_id=None) -> Alert:
        self._n += 1
        ctx = {"time": f"{ts:%H:%M}", "zone_name": self.site.zone_name(zone), **ctx}
        fmt = lambda s: s.format_map(_Safe(ctx))
        msg = fmt(r.message)
        return Alert(alert_id=f"A{self._n:04d}", rule_id=r.id, severity=r.severity, timestamp=ts, zone=zone,
                     message=msg[:1].upper() + msg[1:], recommendation=fmt(r.recommendation),
                     frame_id=frame_id, track_id=track_id)

    def evaluate_observation(self, o: Observation) -> list[Alert]:
        out = []
        for r in self.rules:
            if r.when is None or not matches(r.when, o):
                continue
            key = (r.id, o.track_id, o.visit_no)
            if key in self._fired:
                continue
            self._fired.add(key)
            ctx = {"name": o.name, "visits": o.visit_no, "dwell_min": int(o.dwell_s // 60),
                   "value": o.detection.action or o.detection.state or ""}
            out.append(self._alert(r, o.timestamp, o.zone, ctx, o.frame_id, o.track_id))
        return out

    def evaluate_telemetry(self, tel: Telemetry, outside_geofence: bool, zone: str | None,
                           frame_id: int | None = None) -> list[Alert]:
        out = []
        values = {"battery_pct": tel.battery_pct, "altitude_m": tel.altitude_m, "speed_mps": tel.speed_mps,
                  "outside_geofence": outside_geofence}
        for r in self.rules:
            if r.telemetry is None:
                continue
            v = values[r.telemetry.field]
            if not OPS[r.telemetry.op](v, r.telemetry.value):
                continue
            last = self._last_tel.get(r.id)
            if last and tel.timestamp - last < timedelta(minutes=r.cooldown_minutes):
                continue
            self._last_tel[r.id] = tel.timestamp
            out.append(self._alert(r, tel.timestamp, zone, {"value": v, "name": "Drone"}, frame_id))
        return out


class _Safe(dict):
    def __missing__(self, k):
        return "{" + k + "}"
