"""Cross-frame / cross-patrol object tracker with coverage-aware visit counting.

Why this exists: a patrolling drone only sees each zone for ~30 s every patrol, so
"the blue F150 entered twice today" or "a person is loitering" cannot be decided from
a single frame. We need identity over time.

* Re-identification by attribute compatibility (plate > make/model/colour > type for
  vehicles; clothing for people). Missing fields never conflict, contradictory ones do.
  Fields learned later (e.g. a plate read on the 3rd pass) enrich the track.
* Coverage-aware absence: an object only "departs" after its zone was observed
  `missed_passes_to_depart` times *without* it. Not seeing a zone is not evidence of absence.
  When it is seen again it starts a new visit -> visit counts = "entries".
* Dwell time in the current zone across passes -> loitering detection from a moving drone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from .models import Detection, Event, Observation
from .site import Site

PERMANENT = {"structure"}          # gates never "leave"


@dataclass
class Track:
    track_id: str
    category: str
    label: str
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    plate: Optional[str] = None
    clothing: set[str] = field(default_factory=set)
    carrying: set[str] = field(default_factory=set)
    state: Optional[str] = None
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    visits: int = 0
    zone: Optional[str] = None
    zone_since: datetime | None = None
    missed_passes: int = 0
    departed: bool = False
    sightings: int = 0
    zones_seen: list[str] = field(default_factory=list)
    known_name: Optional[str] = None

    def as_detection(self) -> Detection:
        return Detection(category=self.category, label=self.label, color=self.color, make=self.make,
                         model=self.model, plate=self.plate,
                         attributes=sorted(self.clothing) + sorted(self.carrying), state=self.state)

    @property
    def name(self) -> str:
        base = self.as_detection().display_name()
        return f"{base} ({self.known_name})" if self.known_name else base


class Tracker:
    def __init__(self, site: Site):
        self.site = site
        self.tracks: dict[str, Track] = {}
        self._n = 0
        self.visit_gap = timedelta(minutes=site.visit_gap_minutes)

    # ------------------------------------------------------------ matching
    @staticmethod
    def _clothing(det: Detection) -> set[str]:
        return {a.lower() for a in det.attributes if not a.lower().startswith("carrying")}

    def _score(self, tr: Track, det: Detection, zone: str, ts: datetime) -> int:
        if tr.category != det.category:
            return -1
        lab = det.canonical_label()
        if det.category == "vehicle":
            if tr.label != lab and "vehicle" not in (tr.label, lab):
                return -1
            if tr.plate and det.plate:
                return 10 if tr.plate == det.plate else -1
            score = 0
            for a, b in ((tr.color, det.color), (tr.make, det.make), (tr.model, det.model)):
                if a and b:
                    if a.lower() != b.lower():
                        return -1
                    score += 1
            return score if score >= 1 else -1
        if det.category == "person":
            c = self._clothing(det)
            if c and tr.clothing:
                return 3 if c & tr.clothing else -1
            if not c and not tr.clothing and tr.zone == zone and not tr.departed \
                    and tr.last_seen and ts - tr.last_seen < self.visit_gap:
                return 1
            return -1
        # hazards, animals, structures: same label in same zone
        if tr.label == lab and tr.zone == zone:
            return 2
        return -1

    def _match(self, det: Detection, zone: str, ts: datetime) -> Track | None:
        best, best_s = None, 0
        for tr in self.tracks.values():
            s = self._score(tr, det, zone, ts)
            if s > best_s or (s == best_s and s > 0 and best and tr.last_seen > best.last_seen):
                best, best_s = tr, s
        return best

    # ------------------------------------------------------------ update
    def observe(self, det: Detection, ts: datetime, zone: str, frame_id: int) -> Observation:
        tr = self._match(det, zone, ts)
        new_visit = zone_changed = False
        if tr is None:
            self._n += 1
            prefix = {"vehicle": "V", "person": "P", "animal": "A", "hazard": "H", "structure": "S"}.get(det.category, "O")
            tr = Track(track_id=f"{prefix}{self._n:04d}", category=det.category, label=det.canonical_label(),
                       first_seen=ts, last_seen=ts, visits=1, zone=zone, zone_since=ts)
            self.tracks[tr.track_id] = tr
            new_visit = zone_changed = True
        else:
            if tr.departed or (ts - tr.last_seen) > self.visit_gap:
                tr.visits += 1
                tr.departed = False
                tr.zone_since = ts
                new_visit = True
            if zone != tr.zone:
                tr.zone = zone
                tr.zone_since = ts
                zone_changed = True
        # enrich identity with anything newly observed
        tr.color = tr.color or det.color
        tr.make = tr.make or det.make
        tr.model = tr.model or det.model
        tr.plate = tr.plate or det.plate
        if tr.label == "vehicle" and det.canonical_label() != "vehicle":
            tr.label = det.canonical_label()
        tr.clothing |= self._clothing(det)
        tr.carrying |= {a.lower() for a in det.attributes if a.lower().startswith("carrying")}
        prev_state = tr.state
        tr.state = det.state or tr.state
        tr.last_seen = ts
        tr.missed_passes = 0
        tr.sightings += 1
        if zone not in tr.zones_seen:
            tr.zones_seen.append(zone)
        tr.known_name = self.site.match_known(tr.as_detection(), ts.time())
        if det.category == "structure" and prev_state and det.state and prev_state != det.state:
            zone_changed = True                       # surface as a state change event
        return Observation(frame_id=frame_id, timestamp=ts, zone=zone, zone_name=self.site.zone_name(zone),
                           detection=det, track_id=tr.track_id, name=tr.name, visit_no=tr.visits,
                           is_new_visit=new_visit, zone_changed=zone_changed,
                           dwell_s=(ts - tr.zone_since).total_seconds(),
                           known=tr.known_name is not None, known_name=tr.known_name)

    def close_pass(self, zone: str, seen: set[str], ts: datetime, frame_id: int | None = None) -> list[Event]:
        """Called when the drone finishes observing `zone`. Objects expected there but not seen get a miss."""
        events = []
        for tr in self.tracks.values():
            if tr.departed or tr.zone != zone or tr.track_id in seen or tr.category in PERMANENT:
                continue
            tr.missed_passes += 1
            if tr.missed_passes >= self.site.missed_passes_to_depart:
                tr.departed = True
                zn = self.site.zone_name(zone)
                events.append(Event(timestamp=ts, frame_id=frame_id, track_id=tr.track_id, event_type="departed",
                                    zone=zone, category=tr.category, name=tr.name,
                                    message=f"{tr.name} no longer at {zn} (last seen {tr.last_seen:%H:%M}), {ts:%H:%M}."))
        return events
