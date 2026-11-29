"""Video/day summarisation and agent recommendations (bonus features)."""
from __future__ import annotations

from collections import Counter, defaultdict

from .index import FrameIndex
from .llm import get_chat_model
from .models import SEVERITY_RANK


def _t(ts: str) -> str:
    return ts[11:16]


def _facts(index: FrameIndex) -> dict:
    st = index.stats()
    tracks = index.tracks()
    alerts = index.alerts("info")
    b = index.day_bounds()
    cats = Counter(t["category"] for t in tracks if t["category"] != "structure")
    return {"stats": st, "tracks": tracks, "alerts": alerts, "bounds": b, "cats": cats}


def video_summary(index: FrameIndex, use_llm: bool = True) -> str:
    """One-sentence summary of the whole video / patrol day."""
    f = _facts(index)
    st, alerts, b = f["stats"], f["alerts"], f["bounds"]
    if not b:
        return "No footage has been indexed yet."
    worst = sorted(alerts, key=lambda a: (-SEVERITY_RANK[a["severity"]], a["ts_epoch"]))
    crit = [a for a in worst if a["severity"] in ("critical", "high")]
    template = (f"Across {st['missions']} patrols ({b[0]:%H:%M} to {b[1]:%H:%M}) the drone indexed {st['frames']} frames "
                f"and tracked {f['cats'].get('vehicle', 0)} vehicles and {f['cats'].get('person', 0)} people, raising "
                f"{len(alerts)} alerts" + (f" - most serious: {crit[0]['message']}" if crit else " with nothing serious")
                + (f", plus {len(crit) - 1} other high-priority incidents." if len(crit) > 1 else "."))
    llm = get_chat_model() if use_llm else None
    if llm is None:
        return template
    facts = "\n".join([template] + [f"{_t(a['ts'])} [{a['severity']}] {a['message']}" for a in worst[:10]]
                      + [f"object: {t['name']} visits={t['visits']}" for t in f["tracks"][:20]])
    try:
        msg = llm.invoke("Write ONE sentence (max 45 words) summarising this security drone patrol day for the "
                         "property owner. Mention the most important incidents with times. Facts:\n" + facts)
        return msg.content.strip() if isinstance(msg.content, str) else template
    except Exception:
        return template


def recommendations(index: FrameIndex, use_llm: bool = True) -> list[str]:
    """Actionable recommendations derived from alert patterns (LLM-polished when available)."""
    alerts = index.alerts("low")
    recs: list[str] = []
    by_zone = defaultdict(list)
    for a in alerts:
        by_zone[a["zone"]].append(a)
    # immediate actions for critical incidents
    for a in [a for a in alerts if a["severity"] == "critical"]:
        recs.append(f"[NOW] {a['message']} -> {a['recommendation']}")
    # pattern-level advice
    night_zone = Counter(a["zone"] for a in alerts if a["rule_id"] in
                         ("night_loitering", "perimeter_intrusion", "unknown_vehicle_night", "fence_climbing", "gate_open_after_hours"))
    for z, n in night_zone.most_common(3):
        if n >= 2:
            recs.append(f"[PATROL] {n} night incidents at {z}: add a dedicated hover check there between 23:00-04:00 "
                        f"and a motion-triggered floodlight.")
    if any(a["rule_id"] == "gate_open_after_hours" for a in alerts) and any(
            a["rule_id"] in ("night_loitering", "unknown_vehicle_night") for a in alerts):
        recs.append("[PROCESS] Gate was left open the same night strangers approached it - automate gate closing at 21:00.")
    if any(a["rule_id"] == "repeat_unknown_vehicle" for a in alerts):
        recs.append("[OWNER] Confirm the repeat-visiting vehicle; if expected, add its plate to known_vehicles to cut noise.")
    if any(a["rule_id"] == "drone_battery_low" for a in alerts):
        recs.append("[FLEET] A patrol was aborted for low battery - inspect dock charging contacts; zones after the abort were not covered.")
    if any(a["rule_id"] == "drone_geofence_breach" for a in alerts):
        recs.append("[FLEET] GPS glitch caused a geofence breach - enable RTK or vision-based positioning near the east wall.")
    if not recs:
        recs.append("No action needed - all patrols were routine.")
    llm = get_chat_model() if use_llm else None
    if llm is None:
        return recs
    try:
        msg = llm.invoke("You are a security consultant. Rewrite these drone-derived recommendations as a prioritised list "
                         "of at most 6 short bullet points for a property owner. Keep tags like [NOW]. One per line, no preamble.\n"
                         + "\n".join(recs))
        lines = [l.strip(" -*•") for l in msg.content.splitlines() if l.strip()]
        return lines or recs
    except Exception:
        return recs
