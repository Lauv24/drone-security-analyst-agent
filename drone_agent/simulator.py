"""Simulated docked-drone patrol day: telemetry + text frame descriptions.

The scenario is a 24h "patrol day" (06:00 -> 06:00) with a patrol every N minutes.
Each patrol flies the site's patrol route, captures a few frames per zone and returns
to dock. Planted events (ground truth) let us test the whole pipeline end-to-end.

Descriptions are deliberately written with varied phrasing, synonyms, occluded plates
and missed detections so the downstream parser / tracker have to be robust, like they
would be with a real VLM.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator, Optional

from .models import Frame, Telemetry
from .site import Site

DAY = datetime(2026, 11, 28)


def T(hhmm: str, next_day: bool = False) -> datetime:
    h, m = map(int, hhmm.split(":"))
    return DAY + timedelta(days=1 if next_day else 0, hours=h, minutes=m)


@dataclass
class Appearance:
    zone: str
    start: datetime
    end: datetime
    action: Optional[str] = None
    state: Optional[str] = None


@dataclass
class SimObject:
    key: str
    category: str
    label: str
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    plate: Optional[str] = None
    attributes: list[str] = field(default_factory=list)
    schedule: list[Appearance] = field(default_factory=list)

    def at(self, ts: datetime, zone: str) -> Optional[Appearance]:
        for a in self.schedule:
            if a.zone == zone and a.start <= ts < a.end:
                return a
        return None


def default_scenario() -> list[SimObject]:
    """The planted events used for the demo and the test-suite."""
    return [
        SimObject("innova", "vehicle", "car", "white", "Toyota", "Innova", "MH12XY9876", schedule=[
            Appearance("garage", T("06:00"), T("08:40"), "parked"),
            Appearance("main_gate", T("19:00"), T("19:05"), "entering"),
            Appearance("garage", T("19:05"), T("06:00", True), "parked"),
        ]),
        SimObject("f150", "vehicle", "truck", "blue", "Ford", "F150", "MH14CD4321", schedule=[
            Appearance("main_gate", T("07:25"), T("07:35"), "entering"),
            Appearance("garage", T("07:35"), T("09:10"), "parked"),
            Appearance("main_gate", T("11:58"), T("12:02"), "entering"),
            Appearance("garage", T("12:02"), T("13:15"), "parked"),
        ]),
        SimObject("gardener", "person", "person", attributes=["green uniform", "carrying lawn mower"], schedule=[
            Appearance("backyard", T("10:00"), T("12:40"), "mowing the lawn"),
        ]),
        SimObject("visitor", "person", "person", attributes=["red shirt"], schedule=[
            Appearance("front_door", T("15:25"), T("15:40"), "ringing the doorbell"),
        ]),
        SimObject("van", "vehicle", "van", "white", plate="MH12EF5555", schedule=[
            Appearance("driveway", T("14:00"), T("14:20"), "parked"),
        ]),
        SimObject("courier", "person", "person", attributes=["brown uniform", "carrying package"], schedule=[
            Appearance("front_door", T("14:00"), T("14:20"), "delivering a package"),
        ]),
        SimObject("smoke", "hazard", "smoke", "grey", schedule=[
            Appearance("backyard", T("16:20"), T("16:50"), "rising near the shed"),
        ]),
        SimObject("dog", "animal", "dog", "brown", schedule=[
            Appearance("backyard", T("17:00"), T("18:05"), "running"),
        ]),
        SimObject("gate", "structure", "gate", schedule=[
            Appearance("main_gate", T("06:00"), T("21:00"), state="closed"),
            Appearance("main_gate", T("21:00"), T("23:10"), state="open"),
            Appearance("main_gate", T("23:10"), T("06:00", True), state="closed"),
        ]),
        SimObject("guard", "person", "person", attributes=["security uniform"], schedule=[
            Appearance("front_door", T("20:00"), T("06:00", True), "standing on duty"),
        ]),
        SimObject("loiterer", "person", "person", attributes=["dark hoodie"], schedule=[
            Appearance("main_gate", T("23:20"), T("00:25", True), "pacing near the gate"),
        ]),
        SimObject("intruder", "person", "person", attributes=["black jacket"], schedule=[
            Appearance("perimeter_north", T("02:25", True), T("02:40", True), "climbing the fence"),
        ]),
        SimObject("sedan", "vehicle", "sedan", "black", attributes=["lights off"], schedule=[
            Appearance("main_gate", T("03:10", True), T("03:50", True), "parked"),
        ]),
    ]


# ---------------------------------------------------------------- phrasing
EMPTY = ["No activity detected.", "Area clear, nothing notable.", "Empty {zone}, no movement.",
         "Clear view of the {zone}; no objects of interest.", "Nothing moving in the {zone}."]
PERSON_NOUNS = ["person", "man", "individual", "figure"]


def describe(obj: SimObject, app: Appearance, zone_name: str, rng: random.Random, night: bool) -> str:
    if obj.category == "vehicle":
        plate = ""
        if obj.plate:
            r = rng.random()
            if r < 0.55:
                plate = f", plate {obj.plate}"
            elif r < 0.7:
                plate = ", plate partially occluded"
        model = obj.model or ""
        if model and rng.random() < 0.3:
            model = model[0] + "-" + model[1:]        # "F-150" variant
        label = obj.label
        if label == "truck" and rng.random() < 0.5:
            label = rng.choice(["pickup truck", "pickup"])
        noun = " ".join(p for p in [obj.color, obj.make, model, label] if p)
        extra = f" with {obj.attributes[0]}" if obj.attributes else ""
        style = rng.randint(0, 2)
        if style == 0:
            return f"{noun.capitalize()}{extra} {app.action} at the {zone_name}{plate}"
        if style == 1:
            return f"{app.action.capitalize()} near {zone_name}: {noun}{extra}{plate}"
        return f"Vehicle - {noun}{extra}, {app.action}{plate}"
    if obj.category == "person":
        noun = rng.choice(PERSON_NOUNS)
        clothing = obj.attributes[0]
        carry = [a for a in obj.attributes[1:]]
        wear = rng.choice([f"in {clothing}", f"wearing {clothing}"])
        carry_s = f", {carry[0]}" if carry else ""
        if rng.random() < 0.5:
            return f"{noun.capitalize()} {wear} {app.action} at {zone_name}{carry_s}"
        return f"{noun.capitalize()} {wear}{carry_s}, {app.action}"
    if obj.category == "hazard":
        return rng.choice([f"{obj.color.capitalize()} {obj.label} {app.action}",
                           f"Visible {obj.label} {app.action} in the {zone_name}"])
    if obj.category == "animal":
        return f"{obj.color.capitalize()} {obj.label} {app.action} in the {zone_name}"
    if obj.category == "structure":
        if app.state == "open":
            return rng.choice(["Main gate is open", "Gate left open", "Gate open, no one nearby"])
        return rng.choice(["Gate closed", "Main gate shut"]) if rng.random() < 0.5 else ""
    return ""


# ---------------------------------------------------------------- simulator
class PatrolSimulator:
    def __init__(self, site: Site, scenario: list[SimObject] | None = None, seed: int = 7,
                 patrol_minutes: int = 30, frames_per_zone: int = 3, frame_interval_s: int = 10,
                 transit_s: int = 20, miss_rate: float = 0.05, faults: bool = True,
                 extra_traffic: float = 0.0):
        self.site = site
        self.scenario = scenario if scenario is not None else default_scenario()
        self.rng = random.Random(seed)
        self.patrol_minutes = patrol_minutes
        self.frames_per_zone = frames_per_zone
        self.frame_interval_s = frame_interval_s
        self.transit_s = transit_s
        self.miss_rate = miss_rate
        self.faults = faults
        self.extra_traffic = extra_traffic
        self._extra_id = 0

    def _random_object(self, zone: str, ts: datetime) -> SimObject:
        """Background traffic for scalability tests."""
        self._extra_id += 1
        rng = self.rng
        if rng.random() < 0.5:
            o = SimObject(f"x{self._extra_id}", "person", "person",
                          attributes=[f"{rng.choice(['blue','grey','yellow','white','orange'])} "
                                      f"{rng.choice(['t-shirt','kurta','jacket','cap'])}"])
            act = rng.choice(["walking", "talking on phone", "jogging"])
        else:
            o = SimObject(f"x{self._extra_id}", "vehicle", rng.choice(["car", "suv", "motorcycle"]),
                          rng.choice(["silver", "red", "grey", "white"]),
                          plate=f"MH{rng.randint(10,50)}{rng.choice('ABCDEFGH')}{rng.choice('JKLMN')}{rng.randint(1000,9999)}")
            act = rng.choice(["driving", "parked"])
        o.schedule = [Appearance(zone, ts - timedelta(minutes=1), ts + timedelta(minutes=2), act)]
        return o

    def frames(self, start: datetime | None = None, hours: float = 24) -> Iterator[Frame]:
        start = start or T("06:00")
        end = start + timedelta(hours=hours)
        fid = 0
        mission_no = 0
        t0 = start
        while t0 < end:
            mission_no += 1
            mission_id = f"M{mission_no:03d}-{t0:%H%M}"
            battery = 100.0
            if self.faults and t0.hour == 4 and t0.minute == 0:
                battery = 27.0                               # dock charging fault
            ts = t0 + timedelta(seconds=60)
            prev_xy = self.site.zone("dock").center
            aborted = False
            for zi, zone_id in enumerate(self.site.patrol_route):
                zone = self.site.zone(zone_id)
                cx, cy = zone.center
                for k in range(self.frames_per_zone):
                    x = cx + self.rng.uniform(-3, 3)
                    y = cy + self.rng.uniform(-3, 3)
                    alt = 35 + self.rng.uniform(-1.5, 1.5)
                    if self.faults and t0.hour == 13 and t0.minute == 30 and zone_id == "backyard" and k == 1:
                        alt = 64.2                           # wind gust / climb
                    if self.faults and t0.hour == 5 and t0.minute == 0 and zone_id == "perimeter_east" and k == 1:
                        x += 45                              # GPS glitch -> geofence breach
                    heading = math.degrees(math.atan2(x - prev_xy[0], y - prev_xy[1])) % 360
                    prev_xy = (x, y)
                    night = ts.hour >= 18 or ts.hour < 6 or (ts.hour == 18 and ts.minute >= 30)
                    lat, lon = self.site.to_latlon(x, y)
                    tel = Telemetry(timestamp=ts, lat=lat, lon=lon, x_m=round(x, 2), y_m=round(y, 2),
                                    altitude_m=round(alt, 1), heading_deg=round(heading, 1),
                                    speed_mps=0.0 if k else 4.5, battery_pct=round(battery, 1),
                                    mission_id=mission_id, waypoint=zone_id, camera="ir" if night else "rgb")
                    objs = list(self.scenario)
                    if self.extra_traffic and self.rng.random() < self.extra_traffic and k == 0:
                        self.scenario_extra = self._random_object(zone_id, ts)
                        objs.append(self.scenario_extra)
                    elif self.extra_traffic and k and getattr(self, "scenario_extra", None) is not None:
                        objs.append(self.scenario_extra)
                    parts, truth = [], []
                    for obj in objs:
                        app = obj.at(ts, zone_id)
                        if not app:
                            continue
                        truth.append({"key": obj.key, "category": obj.category, "label": obj.label,
                                      "color": obj.color, "make": obj.make, "model": obj.model,
                                      "plate": obj.plate, "attributes": obj.attributes,
                                      "action": app.action, "state": app.state})
                        if self.rng.random() < self.miss_rate:
                            continue                         # missed detection
                        s = describe(obj, app, zone.name, self.rng, night)
                        if s:
                            parts.append(s)
                    if not parts:
                        parts = [self.rng.choice(EMPTY).format(zone=zone.name)]
                    prefix = "IR thermal view. " if tel.camera == "ir" else ""
                    fid += 1
                    yield Frame(frame_id=fid, timestamp=ts, description=prefix + "; ".join(parts) + ".",
                                source="simulated", telemetry=tel, truth=truth)
                    ts += timedelta(seconds=self.frame_interval_s)
                    battery -= 1.2
                    if battery < 18:
                        aborted = True                       # return-to-home: rest of route skipped
                        break
                if aborted:
                    break
                self.scenario_extra = None
                ts += timedelta(seconds=self.transit_s)
            t0 += timedelta(minutes=self.patrol_minutes)


def write_jsonl(frames: Iterator[Frame], path: Path | str) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for fr in frames:
            f.write(fr.model_dump_json() + "\n")
            n += 1
    return n


def read_jsonl(path: Path | str) -> Iterator[Frame]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Frame.model_validate(json.loads(line))
