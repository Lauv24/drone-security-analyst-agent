# Architecture – Drone Security Analyst Agent

## 1. Problem framing (what makes this different from a CCTV analytics problem)

| CCTV assumption | Reality for a docked patrol drone | Design consequence |
|---|---|---|
| Camera always sees the same spot | Drone sees each zone ~30 s per patrol | **Coverage-aware tracking**: "not seen" ≠ "gone" unless the zone was actually observed |
| Loitering = person still for N minutes in one view | Person is seen on *separate passes* minutes apart | Dwell time is computed **across passes** per tracked identity |
| Location comes from camera id | Location comes from **telemetry** (GPS → zone polygon) | Telemetry is a first-class input; every frame is geo-tagged before perception |
| One frame = one decision | "Blue F150 entered *twice today*" is a day-level fact | Persistent **object identity** + visit counting |
| Unlimited compute | Edge box on the dock, free-tier API quotas | Cheap local path + VLM only where it adds value, caching, SQLite single-file index |
| Video length is bounded | The agent runs every day, forever | **Hierarchical memory** so LLM context stays constant |

## 2. System overview

```mermaid
flowchart LR
    subgraph Inputs
      T[Telemetry stream<br/>GPS, alt, battery, mission]
      V[Video frames<br/>simulated text / real mp4]
    end
    T --> Z[Zone resolver<br/>GPS → site polygon]
    V --> P{Perceiver}
    Z --> P
    P -->|simulated| TP[Text parser]
    P -->|real video| G[Gemini VLM<br/>telemetry-aware prompt,<br/>structured JSON]
    P -->|offline| L[YOLOv8n + BLIP<br/>CPU]
    TP & G & L --> D[Structured detections]
    D --> TR[Tracker<br/>re-ID, visits, dwell,<br/>coverage-aware departures]
    TR --> R[Rule engine<br/>YAML security + safety rules]
    Z --> R
    TR --> EV[Event log]
    R --> AL[Alerts + recommendations]
    D & EV & AL --> IDX[(Frame index<br/>SQLite + FTS5 + vectors)]
    V -. CLIP / hash embeddings .-> IDX
    EV & AL --> MEM[Hierarchical memory<br/>mission → 6h block → day]
    IDX --> AG[LangChain agent<br/>8 query tools]
    MEM --> AG
    AG --> UI[CLI / Streamlit dashboard]
    AL --> UI
```

## 3. Per-frame processing sequence

```mermaid
sequenceDiagram
    participant Dock as Drone / dock
    participant Pipe as SecurityPipeline
    participant Perc as Perceiver
    participant Trk as Tracker
    participant Rules as RuleEngine
    participant Idx as FrameIndex
    Dock->>Pipe: frame + telemetry (t, lat/lon, alt, battery, mission)
    Pipe->>Pipe: zone = site.zone_at(x,y)
    alt zone or mission changed
        Pipe->>Trk: close_pass(prev_zone, seen_ids) → departures
    end
    Pipe->>Perc: perceive(frame, zone, time, camera)
    Perc-->>Pipe: caption + [Detection]
    loop each detection
        Pipe->>Trk: observe(det, t, zone) → Observation(track_id, visit_no, dwell)
    end
    Pipe->>Rules: evaluate_observation(o) / evaluate_telemetry(tel)
    Rules-->>Pipe: [Alert] (deduped per object-visit / cooldown)
    Pipe->>Idx: frames, detections, events, alerts, embeddings
    Pipe->>Pipe: memory.add(...)  (mission summary on mission change)
```

## 4. Components

| Module | Responsibility | Key decisions |
|---|---|---|
| `site.py` + `config/property.yaml` | Zones, geofence, lat/lon ↔ metres, known vehicles/people | Site knowledge is config, not code – a new property is a YAML file |
| `simulator.py` | 24 h patrol day, 30-min patrols, 3 frames/zone, planted events + faults, ground truth | Varied phrasing, missed detections (5 %), occluded plates (45 %) so downstream logic must be robust |
| `perception/text_parser.py` | Text → `Detection` (category, label, colour, make, model, plate, clothing, action, state) | AI-generated, test-hardened; also parses BLIP captions |
| `perception/vlm.py` | Gemini via LangChain, **structured output** schema, telemetry in prompt, disk cache, RPM limiter | Same `Detection` schema as the parser → everything downstream is source-agnostic |
| `perception/local.py` | YOLOv8n boxes + pixel colour + BLIP caption | Free / offline / private baseline for comparison |
| `tracker.py` | Identity across frames & patrols, visits (= entries), dwell, departures | Attribute compatibility: missing fields never conflict, contradictions do; plate > make/model/colour |
| `rules.py` + `config/rules.yaml` | Declarative rules: categories, labels, zones, time windows (midnight wrap), dwell, visits, known/unknown, actions, telemetry thresholds | Fires once per (rule, object, visit); telemetry rules use cooldowns |
| `index.py` | SQLite tables `frames`, `detections`, `events`, `alerts`, `tracks`, `embeddings`, `summaries` + FTS5 | One file, zero servers – fits the dock's edge computer |
| `embeddings.py` | CLIP ViT-B/32 (text + image in one space) or hash embedder fallback | Text query can retrieve real frames *by pixels* |
| `memory.py` | Mission summaries → 6 h blocks → day; `briefing(budget)` | Priority: critical alerts > recent patrols > older rollups |
| `agent.py` | LangChain `create_agent` with 8 tools; offline intent router | LLM sees briefing + tool results, never raw frames |
| `rules_nl.py` | Plain-English → validated `RuleSpec` → **backtest** on indexed day | Owners tune rules with evidence before going live |
| `summary.py` | One-sentence day summary + prioritised recommendations | Template facts first, LLM polishes (never invents) |

## 5. Index schema

```mermaid
erDiagram
    frames ||--o{ detections : contains
    frames ||--o| embeddings : "vector"
    frames ||--o{ events : "at"
    frames ||--o{ alerts : "evidence"
    tracks ||--o{ detections : "identity"
    frames {
      int frame_id PK
      text ts
      real ts_epoch
      text mission_id
      text zone
      real lat
      real lon
      real altitude
      real battery
      text camera
      text caption
      text image_path
    }
    detections {
      int frame_id FK
      text category
      text label
      text name
      text color
      text make
      text model
      text plate
      text track_id FK
      int visit_no
      real dwell_s
      int known
    }
    tracks {
      text track_id PK
      text name
      text plate
      int visits
      text first_seen
      text last_seen
    }
    alerts {
      text alert_id PK
      text rule_id
      text severity
      text message
      text recommendation
    }
```

Plus `frames_fts` (FTS5, porter stemming) and `summaries(scope, key, text)`.

Query paths:
* **Structured** – `find_objects("truck")`, `find_objects("person", start="23:00", end="01:00")` (HH:MM resolved inside the patrol day, so ranges across midnight work).
* **Keyword** – BM25 over captions.
* **Semantic** – cosine over embeddings.
* **Hybrid** – reciprocal-rank fusion of keyword + semantic.

## 6. Agent design

```mermaid
flowchart TB
    Q[User question] --> A[LLM: Gemini 3.8 Flash<br/>free tier]
    SYS[System prompt:<br/>site + zones + rules of conduct<br/>+ memory briefing ≤ 3.5k chars] --> A
    H[Last 12 Q/A messages<br/>tool chatter dropped] --> A
    A <-->|tool calls| T1[search_frames]
    A <--> T2[find_objects]
    A <--> T3[list_alerts]
    A <--> T4[object_history]
    A <--> T5[zone_activity]
    A <--> T6[timeline]
    A <--> T7[objects_overview]
    A <--> T8[drone_status]
    T1 & T2 & T3 & T4 & T5 & T6 & T7 & T8 --> IDX[(Frame index)]
    A --> ANS[Answer with times + frame ids<br/>+ recommendation]
    A -. no key / quota error .-> OFF[Offline intent router<br/>same tools, template answer]
```

Why a tool-calling agent instead of "stuff the log into the prompt":
1. **Bounded context** – a week of patrols is ~10k frames; tools return only what is asked.
2. **Grounding** – every fact comes from SQL, with frame ids the user can open.
3. **Graceful degradation** – the same tools power the offline router.

## 7. Context management (long videos)

```mermaid
flowchart LR
    F[~21 frames / patrol] --> M[Mission summary<br/>1 line]
    M -->|keep last 6| B[Briefing]
    M -->|older, once a 6 h block is complete| BL[Block summary<br/>1 line / 6 h]
    BL --> B
    AL[High/critical alerts] -->|always first| B
    B -->|≤ budget chars| SYS[Agent system prompt]
```

Measured: 10,015 frames (5 days) → briefing stays at 3,995 chars, 20 block summaries.

## 8. Deployment view (how this maps to a real FlytBase-style dock)

```mermaid
flowchart LR
    subgraph Dock edge computer
      S[RTSP + MAVLink/SRT telemetry ingest] --> PIPE[Pipeline]
      PIPE --> DB[(SQLite index)]
      PIPE --> LOC[YOLO / CLIP local]
    end
    PIPE -->|key frames only, cached| VLM[Gemini API]
    PIPE -->|alerts| N[Push / SMS / guard app]
    DB --> API[Agent API] --> OWN[Owner app / dashboard]
```

Only selected key frames go to the cloud VLM (cost + privacy); detection, tracking, rules and indexing run on the edge.
