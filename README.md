# Drone Security Analyst Agent

Prototype of an AI analyst for a **docked security drone** that patrols one property every day.
It fuses **telemetry** (where/when/altitude/battery) with **video frames** (simulated text or real
video through a VLM). It then:

* **logs** what it sees with context – `Blue Ford F150 spotted at main gate (visit #2), 12:01.`
* raises **real-time alerts** from declarative rules – `Person in dark hoodie loitering at main gate, 00:01 (on site 30 min)`
* **indexes every frame** (SQLite + full-text + vector search) so you can ask *"show all truck events"*
* answers **follow-up questions** through a LangChain agent, writes a **one-sentence summary** and gives **recommendations**

Everything uses **free** tools: the Google Gemini free tier (VLM + agent LLM), plus local CLIP, BLIP and YOLOv8n on CPU.
With no API key the whole system still runs offline, using deterministic fallbacks.

**Demo videos (with voiceover, ~16 min):** [Google Drive folder](https://drive.google.com/drive/folders/1dhID9ZGU1aBQOudJAL57VQpDqx34XdND?usp=sharing)
1. Problem, design and the full patrol day · 2. Real drone video with a VLM (Gemini vs BLIP vs YOLO vs CLIP) ·
3. Frame index, agent Q&A, context management · 4. Tests and 10,000-frame benchmark · 5. Dashboard, plain-English rules with backtest
**Report:** [docs/report.pdf](docs/report.pdf)

![Architecture](docs/img/architecture.png)

> Docs: [Feature spec](docs/FEATURE_SPEC.md) · [Architecture & diagrams](docs/ARCHITECTURE.md) ·
> [Testing](docs/TESTING.md) · [AI-tools log](docs/AI_TOOLS.md) · [Report (PDF)](docs/report.pdf)

---

## 1. Quick start (Windows / PowerShell – macOS/Linux identical with `source .venv/bin/activate`)

```powershell
git clone https://github.com/Lauv24/drone-security-analyst-agent.git
cd drone-security-analyst-agent
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt                      # core: agent, index, dashboard, tests
# optional local vision stack (YOLO, BLIP, CLIP) - CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-vision.txt
copy .env.example .env                               # then paste your free Gemini key into .env
```

Get a free key at <https://aistudio.google.com/apikey>. A Groq key (<https://console.groq.com/keys>) is an optional fallback.
Free-tier model names change often; `python scripts/probe_models.py` shows which models your key can use.
Put the model name in `GEMINI_MODEL` in `.env`.

#### Fallback chain: never stuck on a rate limit

The agent, NL→rule conversion and summaries use a **fallback chain** built from the keys you have:
`Gemini → Groq → LLM_FALLBACKS`. When a model is busy, rate-limited, down or out of quota, the next one
answers. The tool-calling agent switches models with the same tools, via LangChain's `ModelFallbackMiddleware`.
Two free, local routers can be added as fallbacks, or used on their own:

```
LLM_FALLBACKS=freellmapi,omniroute
FREELLMAPI_KEY=...        # FreeLLMAPI dashboard -> "Copy API key"   (github.com/tashfeenahmed/freellmapi)
OMNIROUTE_API_KEY=...     # OmniRoute dashboard -> Endpoints         (github.com/cheaper-inference/OmniRoute)
```

FreeLLMAPI's desktop port is found automatically; OmniRoute uses its `auto/best-coding` route, which handles
tool calling. Override with `FREELLMAPI_URL` / `OMNIROUTE_URL` and `FREELLMAPI_MODEL` / `OMNIROUTE_MODEL`.
Routers get structured output through function calling, since most free models behind them can't do strict
JSON-schema output. **Vision stays on Gemini**: the routers can't be relied on for images.

Tested live on the simulated day, with the question *"Which vehicles were seen at the main gate today, and at what
times?"*: OmniRoute alone (1 tool call, correct answer in 8.7 s), FreeLLMAPI alone (4 tool calls, correct and more
detailed) and an invalid Gemini key falling back to OmniRoute (correct). Both routers turned *"alert me if anyone is
in the backyard after 10 pm"* into the right rule (`person`, `backyard`, `22:00–06:00`).

### Run the demo

```powershell
python -m drone_agent simulate                       # 24h patrol day -> data/sim_day.jsonl (995 frames)
python -m drone_agent run --show-frames              # stream through pipeline, print logs + alerts, build data/index.db
python -m drone_agent query --object truck           # "show all truck events"
python -m drone_agent query --object person --start 23:00 --end 03:00
python -m drone_agent query --semantic "someone hanging around the entrance at night"
python -m drone_agent query --alerts --min-severity high
python -m drone_agent ask "How many times did the blue truck come today and should I worry?"
python -m drone_agent ask                            # interactive chat (follow-up questions)
python -m drone_agent summary                        # one-sentence summary + recommendations
python -m drone_agent rule "alert me if an unknown person is at the north perimeter at night"   # NL rule + backtest
python -m drone_agent video data/sample_video/carpark_night.mp4 --perceiver gemini --start 23:50   # real video via VLM
streamlit run app.py                                 # dashboard: live replay, index search, alerts, objects, agent, rules
pytest -q                                            # 42 tests
python scripts/benchmark.py --days 5                 # scalability: ~10k frames
```

---

## 2. What it does – sample output

```
LOG   Blue Ford F150 spotted at main gate, 07:31.
LOG   Blue Ford F150 moved to garage, 08:02.
LOG   Blue Ford F150 no longer at garage (last seen 09:03), 10:03.
LOG   Blue Ford F150 spotted at main gate (visit #2), 12:01.
ALERT MEDIUM   Blue Ford F150 entered 2 times today (latest at main gate, 12:01)
ALERT CRITICAL Fire/smoke hazard: Smoke seen at backyard, 16:34
ALERT MEDIUM   Main gate open after hours at main gate, 21:01
ALERT CRITICAL Person in dark hoodie loitering at main gate, 00:01 (on site 30 min)
        -> Dispatch guard to main gate, switch on floodlights, keep drone hovering and recording.
ALERT CRITICAL Person in black jacket climbing the fence at north perimeter, 02:35
ALERT HIGH     Unidentified vehicle (Black car) at main gate, 03:31
ALERT HIGH     Drone battery low (19.8%), 04:02 - returning to dock
```

The gardener, courier, visitor, dog, night guard and the owner's car are all logged but raise **no** alerts.
This is checked by tests.

---

## 3. Design decisions (short version – full reasoning in [ARCHITECTURE.md](docs/ARCHITECTURE.md))

| Decision | Why |
|---|---|
| **Telemetry decides the zone**, not the caption | A drone moves, so location must come from GPS. The VLM is also told the zone, time and camera mode, which gives it context for its description. |
| **One `Detection` schema for every perceiver** (text parser / Gemini / YOLO+BLIP) | Tracking, rules, index and agent don't care where frames came from. The simulated and real-video paths share 100 % of the downstream code. |
| **Coverage-aware tracker** | A patrol drone sees each zone only every 30 min, so *not seen* only means *gone* if the zone was actually observed (2 misses). This makes "entered twice today" and cross-pass loitering possible. |
| **Rules in YAML + NL rule builder with backtest** | Owners change policy without code, and can see how many alerts a new rule *would have* fired today before enabling it. This prevents alert fatigue. |
| **SQLite + FTS5 + embedding BLOBs** | Single file, no server, runs on a dock edge computer. Supports structured, keyword, semantic and hybrid (RRF) queries. |
| **CLIP for embeddings** | Text and images share one space, so the query *"person near fence at night"* finds real frames by pixels. A hash embedder fallback keeps tests offline. |
| **Gemini Flash (free) as VLM, structured output** | Best free multimodal model. Its JSON schema output removes fragile text parsing. Results are cached by image hash to respect free quotas. |
| **Agent = tools over the index + hierarchical memory briefing** | The context size stays constant for days or weeks of footage (measured: 10k frames → 4k-char briefing). Answers cite frame ids. |
| **Offline fallbacks everywhere** | The demo, tests and grading never fail because of a network, key or quota issue. |

---

## 4. Repository layout

```
drone_agent/
  simulator.py        simulated patrol day: telemetry + text frames + ground truth + faults
  site.py             zones, geofence, GPS<->metres, known vehicles/people  (config/property.yaml)
  perception/
    text_parser.py    text/caption -> Detection          (AI-generated, test-hardened)
    vlm.py            Gemini VLM via LangChain, telemetry-aware prompt, structured output, cache
    local.py          YOLOv8n + BLIP + pixel colour, CPU
  tracker.py          re-identification, visits, dwell, coverage-aware departures
  rules.py            YAML rule engine (security + drone safety)       (config/rules.yaml)
  rules_nl.py         plain-English -> rule -> backtest
  index.py            SQLite frame index: structured / FTS5 / semantic / hybrid queries
  embeddings.py       CLIP or hash embeddings
  memory.py           hierarchical context memory (mission -> 6h block -> day)
  agent.py            LangChain tool-calling agent (+ offline router)
  summary.py          one-sentence summary, recommendations
  pipeline.py         per-frame orchestration
  video.py            mp4 -> sampled frames + synthesised telemetry
  __main__.py         CLI
app.py                Streamlit dashboard
tests/                pytest suite (parser, tracker, rules, end-to-end, scalability)
scripts/              benchmark, model probe, LLM check, VLM comparison
docs/                 spec, architecture, testing, AI tools log, report, voiceover script
data/sample_video/    free Pexels clips used for the real-video demo
```

---

## 5. AI tools used and their impact

Short version (detail in [docs/AI_TOOLS.md](docs/AI_TOOLS.md)):

* **Claude Code (Opus)** was my pair programmer in the terminal. It:
  * read the assignment PDF and helped me question it (e.g. the brief mixes "simulate frames as text" with "VLM / CLIP vs BLIP")
  * proposed the architecture, which I then reviewed
  * generated the first drafts of the simulator, text parser, rules YAML, tracker and tests
  * found bugs by running the tests and benchmark – e.g. the memory roll-up created 91 tiny blocks instead of about 20, and YOLO detected 0 cars in aerial footage
  * adapted the code when the free Gemini model was retired mid-project
* **Gemini (free tier)** is part of the product itself: the VLM for real frames, the agent LLM, NL→rule conversion and summary polishing.
* Estimated speed-up: roughly 1 week of solo work done in about 1 day, while I stayed in control of design decisions and reviewed the code.

---

## 6. Limitations & next steps

* COCO YOLO cannot see objects from 40 m+ nadir views. Next step: fine-tune on VisDrone/DOTA, or use an open-vocabulary detector (OWL-ViT / Grounding-DINO).
* Attribute-only re-ID merges look-alike objects in crowded scenes. Next step: add appearance embeddings (CLIP crops) and position.
* Telemetry for real clips is synthesised. With a real dock, MAVLink/SRT telemetry would be joined by timestamp.
* Alert delivery (SMS / push / guard app) and closed-loop drone actions (hover, re-inspect) are stubs.

Licence of sample videos: Pexels free licence (see `data/sample_video/SOURCES.md`).
