"""The streaming pipeline: telemetry + frame -> zone -> perception -> tracking -> rules -> index.

Each stage is a small, swappable component; `SecurityPipeline.process(frame)` is called
once per frame exactly like a live feed would be consumed on the dock's edge computer.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .index import FrameIndex
from .memory import ContextMemory
from .models import Alert, Event, Frame, Observation
from .perception import Perceiver, TextPerceiver
from .rules import RuleEngine, load_rules
from .site import Site
from .tracker import Tracker


@dataclass
class FrameResult:
    frame: Frame
    zone: Optional[str]
    caption: str
    observations: list[Observation] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


class SecurityPipeline:
    def __init__(self, site: Site | None = None, index: FrameIndex | None = None,
                 perceiver: Perceiver | None = None, rules=None, embedder=None,
                 embed_batch: int = 64, on_result: Callable[[FrameResult], None] | None = None):
        self.site = site or Site.load()
        self.index = index if index is not None else FrameIndex(":memory:")
        self.perceiver = perceiver or TextPerceiver()
        self.rules = RuleEngine(rules if rules is not None else load_rules(), self.site)
        self.tracker = Tracker(self.site)
        self.memory = ContextMemory(self.site.zone_name)
        self.memory.on_mission_closed = lambda st, s: self.index.save_summary("mission", st.mission_id, st.start, st.end, s)
        self.embedder = embedder
        self.embed_batch = embed_batch
        self._pending: list[tuple[int, str, Optional[str]]] = []
        self._pass_key: tuple | None = None
        self._pass_seen: set[str] = set()
        self._pass_last_ts = None
        self._pass_last_fid = None
        self.on_result = on_result
        self.frames_processed = 0

    # ------------------------------------------------------------ helpers
    def _close_pass(self) -> list[Event]:
        if self._pass_key is None or self._pass_key[1] is None:
            return []
        return self.tracker.close_pass(self._pass_key[1], self._pass_seen, self._pass_last_ts, self._pass_last_fid)

    def _flush_embeddings(self):
        if not self.embedder or not self._pending:
            return
        img = [(f, p) for f, _, p in self._pending if p and getattr(self.embedder, "modality", "") == "text+image"]
        txt = [(f, c) for f, c, p in self._pending if not (p and getattr(self.embedder, "modality", "") == "text+image")]
        if txt:
            self.index.add_embeddings([f for f, _ in txt], self.embedder.embed_texts([c for _, c in txt]),
                                      self.embedder.name, "text")
        if img:
            self.index.add_embeddings([f for f, _ in img], self.embedder.embed_images([p for _, p in img]),
                                      self.embedder.name, "image")
        self._pending.clear()

    # ------------------------------------------------------------ main step
    def process(self, frame: Frame) -> FrameResult:
        t_start = time.perf_counter()
        tel = frame.telemetry
        z = self.site.zone_at(tel.x_m, tel.y_m)
        zone = z.id if z else "outside"
        zone_name = self.site.zone_name(zone) if z else "outside property"
        res = FrameResult(frame=frame, zone=zone, caption="")

        # 1) pass bookkeeping (coverage-aware absence)
        key = (tel.mission_id, zone)
        if key != self._pass_key:
            res.events += self._close_pass()
            self._pass_key, self._pass_seen = key, set()
        self._pass_last_ts, self._pass_last_fid = frame.timestamp, frame.frame_id
        self.memory.start_frame(tel.mission_id, frame.timestamp, zone)

        # 2) perception
        if isinstance(self.perceiver, TextPerceiver):
            caption, dets = self.perceiver.perceive(frame)
        else:
            caption, dets = self.perceiver.perceive(frame, zone_name)
        res.caption = caption

        # 3) tracking + events
        for d in dets:
            o = self.tracker.observe(d, frame.timestamp, zone, frame.frame_id)
            self._pass_seen.add(o.track_id)
            res.observations.append(o)
            self.memory.add_observation(o)
            cat = d.category
            if cat == "hazard" and o.is_new_visit:
                res.events.append(Event(timestamp=frame.timestamp, frame_id=frame.frame_id, track_id=o.track_id,
                                        event_type="hazard", zone=zone, category=cat, name=o.name,
                                        message=f"{o.name} detected at {zone_name}, {frame.timestamp:%H:%M}."))
            elif cat == "structure":
                if not (o.zone_changed and o.detection.state):
                    continue
                res.events.append(Event(timestamp=frame.timestamp, frame_id=frame.frame_id, track_id=o.track_id,
                                        event_type="state", zone=zone, category=cat, name=o.name,
                                        message=f"{o.detection.label.capitalize()} at {zone_name} is {o.detection.state}, {frame.timestamp:%H:%M}."))
            elif cat not in ("structure", "hazard") and (o.is_new_visit or o.zone_changed):
                verb = "spotted at" if o.is_new_visit else "moved to"
                visit = f" (visit #{o.visit_no})" if o.visit_no > 1 and o.is_new_visit else ""
                res.events.append(Event(timestamp=frame.timestamp, frame_id=frame.frame_id, track_id=o.track_id,
                                        event_type="arrived" if o.is_new_visit else "moved", zone=zone, category=cat,
                                        name=o.name, message=f"{o.name} {verb} {zone_name}{visit}, {frame.timestamp:%H:%M}."))

        # 4) rules
        for o in res.observations:
            res.alerts += self.rules.evaluate_observation(o)
        outside = not self.site.inside_geofence(tel.x_m, tel.y_m)
        res.alerts += self.rules.evaluate_telemetry(tel, outside, zone, frame.frame_id)

        # 5) index + memory
        self.index.add_frame(frame, zone, caption, self.perceiver.name, len(dets))
        self.index.add_observations(res.observations)
        self.index.add_events(res.events)
        self.index.add_alerts(res.alerts)
        for e in res.events:
            self.memory.add_event(e)
        for a in res.alerts:
            self.memory.add_alert(a)
        if self.embedder:
            self._pending.append((frame.frame_id, caption, frame.image_path))
            if len(self._pending) >= self.embed_batch:
                self._flush_embeddings()

        res.logs = [e.message for e in res.events] + [f"ALERT [{a.severity.upper()}] {a.message}" for a in res.alerts]
        res.latency_ms = (time.perf_counter() - t_start) * 1000
        self.frames_processed += 1
        if self.frames_processed % 200 == 0:
            self.index.commit()
        if self.on_result:
            self.on_result(res)
        return res

    def finish(self) -> list[Event]:
        evs = self._close_pass()
        self.index.add_events(evs)
        for e in evs:
            self.memory.add_event(e)
        self._flush_embeddings()
        self.memory.close_mission()
        self.memory._compress(flush=True)
        self.index.save_tracks(self.tracker.tracks.values())
        if self.memory.first_ts:
            self.index.save_summary("day", "day", self.memory.first_ts, self.memory.last_ts,
                                    self.memory.day_summary_text())
            for s, e, txt in self.memory.blocks:
                self.index.save_summary("block", f"{s:%Y%m%d%H%M}", s, e, txt)
        self.index.commit()
        return evs

    def run(self, frames) -> list[FrameResult]:
        out = [self.process(f) for f in frames]
        self.finish()
        return out
