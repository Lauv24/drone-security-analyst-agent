"""Context management for a long-running agent.

A full patrol day is ~1,000 frames / tens of thousands of tokens - too much to put in an
LLM prompt, and it grows every day. We keep a *hierarchical* memory instead:

  frames ──► events/alerts (structured, in SQLite)        - exact recall via tools
         ──► mission summaries (one line per patrol)        - recent detail
         ──► block summaries (6h rollups of old missions)   - compressed history
         ──► day summary                                    - one paragraph

`briefing(budget)` assembles the most useful context that fits a character budget,
always prioritising open high-severity alerts, then recent missions, then older rollups.
The agent gets this briefing in its system prompt and uses tools for anything else.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from .models import SEVERITY_RANK, Alert, Event, Observation


@dataclass
class MissionStats:
    mission_id: str
    start: datetime
    end: datetime
    frames: int = 0
    zones: list[str] = field(default_factory=list)
    names: dict[str, set] = field(default_factory=dict)       # name -> zones
    alerts: list[Alert] = field(default_factory=list)
    departures: list[str] = field(default_factory=list)

    def summary(self, zone_name) -> str:
        head = f"{self.mission_id} ({self.start:%H:%M}-{self.end:%H:%M}, {len(self.zones)} zones)"
        if not self.names and not self.alerts:
            return f"{head}: all quiet."
        seen = "; ".join(f"{n} @ {', '.join(zone_name(z) for z in sorted(zs))}" for n, zs in list(self.names.items())[:6])
        s = f"{head}: {seen}" if seen else head
        if self.departures:
            s += f". Left: {', '.join(self.departures[:4])}"
        if self.alerts:
            s += ". ALERTS: " + " | ".join(f"[{a.severity}] {a.message}" for a in self.alerts[:4])
        return s + "."


class ContextMemory:
    def __init__(self, zone_name, keep_missions: int = 6, block_hours: int = 6, recent: int = 25):
        self.zone_name = zone_name
        self.keep_missions = keep_missions
        self.block_hours = block_hours
        self.recent: deque[str] = deque(maxlen=recent)
        self.mission_summaries: list[tuple[MissionStats, str]] = []
        self.blocks: list[tuple[datetime, datetime, str]] = []
        self.current: Optional[MissionStats] = None
        self.all_alerts: list[Alert] = []
        self.totals = Counter()
        self.name_counter: Counter = Counter()
        self.first_ts: Optional[datetime] = None
        self.last_ts: Optional[datetime] = None
        self.on_mission_closed = None          # callback(stats, summary)

    # ------------------------------------------------------------ ingest
    def start_frame(self, mission_id: str, ts: datetime, zone: str | None):
        self.first_ts = self.first_ts or ts
        self.last_ts = ts
        if self.current is None or self.current.mission_id != mission_id:
            self.close_mission()
            self.current = MissionStats(mission_id, ts, ts)
            self.totals["missions"] += 1
        self.current.end = ts
        self.current.frames += 1
        self.totals["frames"] += 1
        if zone and zone not in self.current.zones:
            self.current.zones.append(zone)

    def add_observation(self, o: Observation):
        if o.detection.category == "structure" and (o.detection.state or "") != "open":
            return
        self.current.names.setdefault(o.name, set()).add(o.zone)
        if o.is_new_visit:
            self.totals[o.detection.category] += 1
            self.name_counter[o.name] += 1

    def add_event(self, e: Event):
        self.recent.append(f"{e.timestamp:%H:%M} {e.message}")
        if e.event_type == "departed" and self.current:
            self.current.departures.append(e.name)

    def add_alert(self, a: Alert):
        self.all_alerts.append(a)
        self.totals["alerts"] += 1
        self.recent.append(f"{a.timestamp:%H:%M} ALERT[{a.severity}] {a.message}")
        if self.current:
            self.current.alerts.append(a)

    def close_mission(self):
        if not self.current:
            return
        s = self.current.summary(self.zone_name)
        self.mission_summaries.append((self.current, s))
        if self.on_mission_closed:
            self.on_mission_closed(self.current, s)
        self.current = None
        self._compress()

    def _compress(self, flush: bool = False):
        """Roll older mission summaries into fixed-size time blocks (only once a block is complete)."""
        while len(self.mission_summaries) > self.keep_missions:
            first = self.mission_summaries[0][0]
            block_start = first.start.replace(minute=0, second=0, microsecond=0)
            block_start = block_start.replace(hour=block_start.hour - block_start.hour % self.block_hours)
            excess = self.mission_summaries[:-self.keep_missions]
            in_block = lambda ms: (ms[0].start - block_start).total_seconds() < self.block_hours * 3600
            group = [ms for ms in excess if in_block(ms)]
            whole_block = [ms for ms in self.mission_summaries if in_block(ms)]
            # only roll up a block once ALL of its missions have aged out of the recent window
            if not group or (len(group) < len(whole_block) and not flush):
                break
            self.mission_summaries = self.mission_summaries[len(group):]
            self.blocks.append(self._block_summary([g[0] for g in group]))

    def _block_summary(self, missions: list[MissionStats]) -> tuple[datetime, datetime, str]:
        names = Counter()
        for m in missions:
            for n in m.names:
                names[n] += 1
        alerts = [a for m in missions for a in m.alerts]
        quiet = sum(1 for m in missions if not m.names and not m.alerts)
        txt = (f"{missions[0].start:%H:%M}-{missions[-1].end:%H:%M}: {len(missions)} patrols ({quiet} quiet). "
               + ("Seen: " + ", ".join(f"{n} x{c}" for n, c in names.most_common(6)) + ". " if names else "")
               + (f"{len(alerts)} alerts: " + " | ".join(f"[{a.severity}] {a.message}" for a in alerts[:5]) if alerts else "No alerts."))
        return missions[0].start, missions[-1].end, txt

    # ------------------------------------------------------------ read
    def stats_line(self) -> str:
        if not self.first_ts:
            return "No frames processed yet."
        t = self.totals
        return (f"Coverage {self.first_ts:%d %b %H:%M} -> {self.last_ts:%d %b %H:%M}: {t['missions']} patrols, "
                f"{t['frames']} frames, {t['vehicle']} vehicle visits, {t['person']} person visits, "
                f"{t['alerts']} alerts.")

    def briefing(self, budget_chars: int = 4000) -> str:
        parts: list[str] = [self.stats_line()]
        urgent = sorted([a for a in self.all_alerts if SEVERITY_RANK[a.severity] >= 3],
                        key=lambda a: (-SEVERITY_RANK[a.severity], a.timestamp))[:8]
        if urgent:
            parts.append("High/critical alerts:\n" + "\n".join(
                f"- {a.timestamp:%H:%M} [{a.severity}] {a.message} (frame {a.frame_id})" for a in urgent))
        recent_ms = [s for _, s in self.mission_summaries[-self.keep_missions:]]
        if recent_ms:
            parts.append("Recent patrols:\n" + "\n".join(f"- {s}" for s in recent_ms))
        if self.blocks:
            parts.append("Earlier (compressed):\n" + "\n".join(f"- {b[2]}" for b in self.blocks))
        if self.recent:
            parts.append("Latest events:\n" + "\n".join(f"- {r}" for r in list(self.recent)[-10:]))
        out = ""
        for p in parts:                         # greedy fill in priority order
            if len(out) + len(p) + 2 > budget_chars:
                room = budget_chars - len(out) - 20
                if room > 200:
                    out += p[:room] + " ...[truncated]\n\n"
                break
            out += p + "\n\n"
        return out.strip()

    def day_summary_text(self) -> str:
        lines = [self.stats_line()]
        lines += [b[2] for b in self.blocks]
        lines += [s for _, s in self.mission_summaries]
        return "\n".join(lines)
