"""Property / site model: zones, geofence, coordinate conversion, known objects."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path
from typing import Optional

import yaml

from .models import Detection

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROPERTY = ROOT / "config" / "property.yaml"

M_PER_DEG_LAT = 111_320.0


@dataclass
class Zone:
    id: str
    name: str
    x0: float
    y0: float
    x1: float
    y1: float

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    @property
    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2


def parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def in_window(t: time, start: time, end: time) -> bool:
    """True if t is inside [start, end); handles windows that wrap midnight."""
    if start <= end:
        return start <= t < end
    return t >= start or t < end


@dataclass
class Site:
    name: str
    origin_lat: float
    origin_lon: float
    bounds: dict
    zones: list[Zone]
    patrol_route: list[str]
    known_vehicles: list[dict] = field(default_factory=list)
    known_people: list[dict] = field(default_factory=list)
    missed_passes_to_depart: int = 2
    visit_gap_minutes: float = 120

    # ---------- loading ----------
    @classmethod
    def load(cls, path: Path | str = DEFAULT_PROPERTY) -> "Site":
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        trk = cfg.get("tracking", {})
        return cls(
            name=cfg["name"],
            origin_lat=cfg["origin"]["lat"],
            origin_lon=cfg["origin"]["lon"],
            bounds=cfg["bounds"],
            zones=[Zone(**z) for z in cfg["zones"]],
            patrol_route=cfg["patrol_route"],
            known_vehicles=cfg.get("known_vehicles", []),
            known_people=cfg.get("known_people", []),
            missed_passes_to_depart=trk.get("missed_passes_to_depart", 2),
            visit_gap_minutes=trk.get("visit_gap_minutes", 120),
        )

    # ---------- geometry ----------
    def zone_at(self, x: float, y: float) -> Zone | None:
        for z in self.zones:
            if z.contains(x, y):
                return z
        return None

    def zone(self, zone_id: str) -> Zone:
        return next(z for z in self.zones if z.id == zone_id)

    def zone_name(self, zone_id: Optional[str]) -> str:
        if not zone_id:
            return "unknown area"
        for z in self.zones:
            if z.id == zone_id:
                return z.name
        return zone_id.replace("_", " ")

    def inside_geofence(self, x: float, y: float, margin: float = 5.0) -> bool:
        b = self.bounds
        return (b["x0"] - margin) <= x <= (b["x1"] + margin) and (b["y0"] - margin) <= y <= (b["y1"] + margin)

    def to_latlon(self, x: float, y: float) -> tuple[float, float]:
        lat = self.origin_lat + y / M_PER_DEG_LAT
        lon = self.origin_lon + x / (M_PER_DEG_LAT * math.cos(math.radians(self.origin_lat)))
        return round(lat, 7), round(lon, 7)

    def to_xy(self, lat: float, lon: float) -> tuple[float, float]:
        y = (lat - self.origin_lat) * M_PER_DEG_LAT
        x = (lon - self.origin_lon) * M_PER_DEG_LAT * math.cos(math.radians(self.origin_lat))
        return x, y

    # ---------- known objects ----------
    def match_known(self, det: Detection, t: time) -> Optional[str]:
        if det.category == "vehicle" and det.plate:
            for kv in self.known_vehicles:
                if kv["plate"].replace(" ", "").upper() == det.plate.replace(" ", "").upper():
                    return kv["name"]
        if det.category == "person":
            attrs = {a.lower() for a in det.attributes}
            for kp in self.known_people:
                if attrs & {a.lower() for a in kp["attributes"]}:
                    hrs = kp.get("allowed_hours")
                    if not hrs or in_window(t, parse_hhmm(hrs[0]), parse_hhmm(hrs[1])):
                        return kp["name"]
        return None
