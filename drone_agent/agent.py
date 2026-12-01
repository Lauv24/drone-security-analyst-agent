"""Security Analyst Agent (LangChain tool-calling agent over the frame index).

Design
* The LLM never sees raw frames. It gets a compact *briefing* (hierarchical memory,
  see memory.py) in its system prompt and calls tools for exact facts. This keeps
  context small no matter how long the video is, and grounds answers in the index.
* Tools are thin wrappers over FrameIndex queries and return compact text with frame
  ids + times so answers are verifiable.
* Conversation history is trimmed to the last N turns (follow-up questions work,
  context stays bounded).
* If no free LLM key is configured, an offline intent router answers using the same
  tools, so the demo and tests never depend on network access.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Optional

from langchain_core.tools import StructuredTool

from .index import FrameIndex
from .llm import get_chat_models, msg_text, provider_chain
from .site import Site

SYSTEM = """You are the Security Analyst Agent for a docked patrol drone guarding "{site}".
Zones: {zones}.
You answer the property owner's / security team's questions about what the drone observed.

Rules:
- Use the tools to look up facts. Never invent objects, times or frame ids.
- Cite times (HH:MM) and frame ids for key claims, e.g. "(frame 757, 00:01)".
- Times like 00:01 belong to the night after the patrol day started (patrol day runs from the first frame).
- Be concise and practical. When risk is involved, end with a short recommendation.
- If the data does not contain the answer, say so.

Current situation briefing (auto-generated, compressed memory):
{briefing}
"""


def _fmt_time(ts: str) -> str:
    return ts[11:16] if ts and len(ts) >= 16 else ts


def briefing_from_index(index: FrameIndex, budget: int = 3500) -> str:
    st = index.stats()
    parts = [f"Indexed: {st['frames']} frames, {st['missions']} patrols, {st['tracks']} tracked objects, {st['alerts']} alerts."]
    hi = index.alerts("high")
    if hi:
        parts.append("High/critical alerts:\n" + "\n".join(
            f"- {_fmt_time(a['ts'])} [{a['severity']}] {a['message']} (frame {a['frame_id']})" for a in hi[:10]))
    day = index.summaries("day")
    if day:
        parts.append("Patrol log (compressed):\n" + day[0]["text"])
    out = "\n\n".join(parts)
    return out[:budget] + (" ...[truncated]" if len(out) > budget else "")


class SecurityTools:
    """Plain-python query functions; wrapped as LangChain tools below."""

    def __init__(self, index: FrameIndex, site: Site, embedder=None):
        self.index, self.site, self.embedder = index, site, embedder

    def _zone_id(self, z: str | None) -> str | None:
        if not z:
            return None
        z = z.lower().strip()
        for zone in self.site.zones:
            if z in (zone.id, zone.name) or z.replace(" ", "_") == zone.id:
                return zone.id
        return z

    def search_frames(self, query: str, k: int = 8) -> str:
        """Search indexed frames by meaning/keywords (hybrid BM25 + embedding). Use for open-ended questions."""
        rows = self.index.hybrid_search(query, self.embedder, k=k)
        if not rows:
            return "No matching frames."
        return "\n".join(f"frame {r['frame_id']} | {_fmt_time(r['ts'])} | {r['zone']} | {r['caption'][:160]}" for r in rows)

    def find_objects(self, term: str = "", zone: str = "", start: str = "", end: str = "") -> str:
        """Find detections of an object type/description (e.g. 'truck', 'person', 'blue', 'hoodie', a plate),
        optionally filtered by zone and HH:MM time range. Returns one line per distinct object with its sightings."""
        rows = self.index.find_objects(term or None, zone=self._zone_id(zone), start=start or None, end=end or None, limit=2000)
        if not rows:
            return f"No detections for '{term}'."
        by_track = defaultdict(list)
        for r in rows:
            by_track[(r["track_id"], r["name"])].append(r)
        lines = [f"{len(rows)} detections of {len(by_track)} distinct objects:"]
        for (tid, name), rs in list(by_track.items())[:15]:
            visits = sorted({r["visit_no"] for r in rs})
            zones = sorted({r["zone"] for r in rs})
            lines.append(f"- {name} [{tid}] visits {visits}; zones {zones}; first {_fmt_time(rs[0]['ts'])} "
                         f"(frame {rs[0]['frame_id']}), last {_fmt_time(rs[-1]['ts'])} (frame {rs[-1]['frame_id']}); "
                         f"{len(rs)} sightings")
        return "\n".join(lines)

    def list_alerts(self, min_severity: str = "low", start: str = "", end: str = "") -> str:
        """List alerts at or above a severity (info/low/medium/high/critical), optionally in an HH:MM time range."""
        rows = self.index.alerts(min_severity, start or None, end or None)
        if not rows:
            return "No alerts in that range."
        return "\n".join(f"{_fmt_time(a['ts'])} [{a['severity']}] {a['message']} | rule={a['rule_id']} frame={a['frame_id']}"
                         f" | recommended: {a['recommendation']}" for a in rows)

    def object_history(self, description: str) -> str:
        """Full history of a specific object across the day (visits/entries, zones, times). E.g. 'blue Ford F150', 'dark hoodie'."""
        tracks = self.index.tracks(description)
        if not tracks:
            for w in description.split():                # loosen: try individual words
                tracks = self.index.tracks(w)
                if tracks:
                    break
        if not tracks:
            return f"No tracked object matches '{description}'."
        out = []
        for t in tracks[:5]:
            tl = self.index.track_timeline(t["track_id"])
            visits = defaultdict(list)
            for r in tl:
                visits[r["visit_no"]].append(r)
            vtxt = "; ".join(f"visit {v}: {_fmt_time(rs[0]['ts'])}-{_fmt_time(rs[-1]['ts'])} at "
                             f"{', '.join(dict.fromkeys(self.site.zone_name(r['zone']) for r in rs))} (frames {rs[0]['frame_id']}..{rs[-1]['frame_id']})"
                             for v, rs in visits.items())
            out.append(f"{t['name']} [{t['track_id']}] plate={t['plate'] or 'unknown'} known={t['known_name'] or 'no'}; "
                       f"{t['visits']} visit(s): {vtxt}")
        return "\n".join(out)

    def zone_activity(self, zone: str, start: str = "", end: str = "") -> str:
        """Events (arrivals, departures, hazards, gate state) in a zone, optionally within an HH:MM range."""
        rows = self.index.events(start or None, end or None, zone=self._zone_id(zone))
        if not rows:
            return f"No events at {zone} in that range."
        return "\n".join(f"{_fmt_time(e['ts'])} {e['message']} (frame {e['frame_id']})" for e in rows[:40])

    def timeline(self, start: str = "", end: str = "") -> str:
        """Chronological event log for an HH:MM time range (all zones)."""
        rows = self.index.events(start or None, end or None)
        alerts = self.index.alerts("low", start or None, end or None)
        items = [(e["ts_epoch"], f"{_fmt_time(e['ts'])} {e['message']}") for e in rows]
        items += [(a["ts_epoch"], f"{_fmt_time(a['ts'])} ALERT[{a['severity']}] {a['message']}") for a in alerts]
        items.sort()
        return "\n".join(t for _, t in items[:60]) or "Nothing recorded in that range."

    def objects_overview(self) -> str:
        """Inventory of every distinct object seen in the video/day, grouped by category with visit counts."""
        tracks = self.index.tracks()
        if not tracks:
            return "No objects tracked."
        groups = defaultdict(list)
        for t in tracks:
            groups[t["category"]].append(t)
        lines = []
        for cat, ts in groups.items():
            lines.append(f"{cat} ({len(ts)}): " + "; ".join(
                f"{t['name']} - {t['visits']} visit(s), first {_fmt_time(t['first_seen'])}" for t in ts))
        return "\n".join(lines)

    def drone_status(self, time: str) -> str:
        """Drone telemetry (position, zone, altitude, battery, mission) closest to an HH:MM time."""
        rows = self.index.frames_between(time, None, limit=1)
        if not rows:
            return "No telemetry at that time."
        f = rows[0]
        return (f"{_fmt_time(f['ts'])} mission {f['mission_id']} over {f['zone']} at ({f['lat']}, {f['lon']}), "
                f"alt {f['altitude']} m, battery {f['battery']}%, camera {f['camera']} (frame {f['frame_id']})")

    def as_langchain_tools(self) -> list[StructuredTool]:
        fns = [self.search_frames, self.find_objects, self.list_alerts, self.object_history,
               self.zone_activity, self.timeline, self.objects_overview, self.drone_status]
        return [StructuredTool.from_function(f, name=f.__name__, description=f.__doc__) for f in fns]


TIME_RANGE = re.compile(r"(\d{1,2}:\d{2})\s*(?:-|to|and|until|till)\s*(\d{1,2}:\d{2})")


class SecurityAgent:
    def __init__(self, index: FrameIndex, site: Site | None = None, embedder=None, memory=None,
                 max_history: int = 12, offline: bool = False):
        self.site = site or Site.load()
        self.index = index
        self.tools = SecurityTools(index, self.site, embedder)
        self.memory = memory
        self.max_history = max_history
        self.history: list = []
        # One model per provider; the agent falls back through them (see _build).
        self.models = [] if offline else get_chat_models()
        self.llm = self.models[0] if self.models else None
        self.mode = "offline" if self.llm is None else provider_chain()
        self._agent = None
        self.last_trace: list[str] = []

    def system_prompt(self) -> str:
        brief = self.memory.briefing(3500) if self.memory else briefing_from_index(self.index)
        zones = ", ".join(f"{z.id} ({z.name})" for z in self.site.zones)
        return SYSTEM.format(site=self.site.name, zones=zones, briefing=brief)

    def _build(self):
        tools = self.tools.as_langchain_tools()
        try:                                             # LangChain >= 1.0
            from langchain.agents import create_agent
            middleware = []
            if len(self.models) > 1:
                # busy / rate-limited / down model -> next provider in the chain, with the same tools
                from langchain.agents.middleware import ModelFallbackMiddleware
                middleware.append(ModelFallbackMiddleware(*self.models[1:]))
            return create_agent(self.llm, tools, system_prompt=self.system_prompt(), middleware=middleware)
        except ImportError:                              # older: LangGraph prebuilt ReAct agent
            from langgraph.prebuilt import create_react_agent
            return create_react_agent(self.llm, tools, prompt=self.system_prompt())

    def ask(self, question: str) -> str:
        self.last_trace = []
        if self.llm is None:
            return self._offline_answer(question)
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        if self._agent is None:
            self._agent = self._build()
        msgs = self.history[-self.max_history:] + [HumanMessage(question)]
        try:
            out = self._agent.invoke({"messages": msgs}, {"recursion_limit": 16})
        except Exception as e:
            ans = self._offline_answer(question)
            return f"(LLM unavailable: {e.__class__.__name__}; answered offline)\n{ans}"
        new = out["messages"][len(msgs) - 1:]
        for m in new:
            if isinstance(m, AIMessage) and m.tool_calls:
                for tc in m.tool_calls:
                    self.last_trace.append(f"{tc['name']}({json.dumps(tc['args'])})")
        text = msg_text(out["messages"][-1])
        self.history += [HumanMessage(question), AIMessage(text)]   # keep only Q/A, not tool chatter
        return text

    # ------------------------------------------------------------ offline fallback
    def _offline_answer(self, q: str) -> str:
        ql = q.lower()
        tr = TIME_RANGE.search(ql)
        start, end = (tr.group(1), tr.group(2)) if tr else ("", "")
        t = self.tools
        def call(name, *a):
            self.last_trace.append(f"{name}{a}")
            return getattr(t, name)(*a)
        if "summar" in ql or "what happened" in ql and not tr:
            from .summary import video_summary
            return video_summary(self.index, use_llm=False)
        if "alert" in ql or "suspicious" in ql or "threat" in ql:
            sev = "high" if any(w in ql for w in ("critical", "serious", "high", "urgent")) else "low"
            return call("list_alerts", sev, start, end)
        if "what objects" in ql or "which objects" in ql or "everything" in ql or "inventory" in ql:
            return call("objects_overview")
        if "battery" in ql or "telemetry" in ql or "where was the drone" in ql:
            tm = re.search(r"\d{1,2}:\d{2}", ql)
            return call("drone_status", tm.group(0) if tm else "06:00")
        if tr and not any(w in ql for w in ("truck", "car", "person", "van", "vehicle", "dog")):
            return call("timeline", start, end)
        if any(w in ql for w in ("how many times", "entered", "visits", "history", "come back", "came back")):
            m = re.search(r"(blue|white|black|red|grey|silver)?\s*(ford|toyota)?\s*(f150|f-150|innova)?\s*"
                          r"(truck|car|van|sedan|pickup|person|hoodie|jacket)", ql)
            return call("object_history", m.group(0).strip() if m else ql)
        for zone in self.site.zones:
            if zone.name in ql or zone.id in ql:
                return call("zone_activity", zone.id, start, end)
        for term in ("truck", "car", "van", "sedan", "vehicle", "person", "people", "dog", "smoke", "fire", "gate"):
            if re.search(rf"\b{term}s?\b", ql):
                return call("find_objects", term, "", start, end)
        return call("search_frames", q)
