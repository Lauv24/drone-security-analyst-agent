# Feature Spec – Drone Security Analyst Agent

## Problem
Properties with a docked patrol drone produce hours of aerial video every day. Nobody watches it.
Incidents are found late (or never), and simple questions take a human hours of scrubbing through footage,
for example: *"Did that blue pickup come back?"* or *"Was anyone at the gate last night?"*

## Value to the property owner
**"Your drone doesn't just record – it understands, remembers and warns."**

1. **Faster response:** security-relevant events become alerts within one frame of being seen, with a
   recommended action. Example: a person loitering at the gate at midnight → guard dispatched, lights on.
2. **Memory of the property:** every vehicle and person is logged with time, place and identity across patrols.
   This lets the system answer questions like *"the blue F150 entered twice today"* that a single camera frame cannot.
3. **Footage you can search:** ask in plain English ("show all truck events", "anyone near the fence after 2 am?")
   instead of watching video.
4. **Fewer false alarms:** known people and vehicles (gardener, guard, owner's car) and daytime routine are
   logged but not alerted. New rules can be backtested before they go live.
5. **Drone safety included:** low battery, geofence breach and altitude limit are monitored with the same engine.

## Users
* **Property owner:** daily summary, questions, rule changes in plain English.
* **Security guard / control room:** real-time alerts with evidence frames and recommendations.
* **Drone operations (FlytBase-style fleet):** mission health (aborted patrols, GPS glitches).

## Key requirements

| # | Requirement | Acceptance criteria (tested) |
|---|---|---|
| R1 | **Contextual event logging.** Every detection is placed in time and zone (from telemetry) and linked to a persistent identity. Arrivals, zone changes and departures are logged. | `Blue Ford F150 spotted at main gate, 07:31.` · 2nd visit counted after 2 observed misses · same car matched with or without a readable plate |
| R2 | **Real-time rule-based alerts** with severity, de-duplication and a recommendation. Rules cover time windows across midnight, dwell across patrol passes, repeat visits, known/unknown, zones, hazards and telemetry. | Loitering alert at **00:01**, fence climbing 02:35, smoke 16:34, unknown car 03:31, battery 04:02 · **zero** alerts for benign actors · each rule fires once per object-visit |
| R3 | **Queryable frame index + agent.** Every frame is stored with telemetry, caption, detections and an embedding. It can be queried by time, object, zone, keyword or meaning, and through a conversational agent that cites frame ids. | "show all truck events" returns only the F150 (2 visits) · 23:00–01:00 range works across midnight · semantic search finds the loiterer · agent answers follow-ups |

### Non-functional
* Runs on an edge-class CPU: >1,000 frames/s for the pipeline excluding the VLM, and query latency in milliseconds at 10k frames.
* The LLM context stays bounded regardless of footage length (hierarchical memory).
* Works fully offline (degraded) and on free API tiers (caching and rate limits).

## Out of scope for the prototype
Live RTSP ingest, real MAVLink telemetry, alert delivery channels (SMS/push), and closed-loop drone commands.
