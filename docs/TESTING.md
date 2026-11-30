# Testing & Validation

Run everything: `pytest -q` (42 tests, about 7 s, fully offline – the hash embedder and deterministic simulator are used).

## 1. Strategy

| Layer | How it is validated |
|---|---|
| Perception (text) | Unit tests on tricky phrasings, plus **precision/recall vs simulator ground truth** over the whole day |
| Tracking | Unit tests for re-ID, conflicting attributes, enrichment, coverage-aware departure, dwell across passes |
| Rules | Unit tests for midnight-wrapping windows, de-duplication, known-person suppression, telemetry cooldowns |
| End-to-end | The full 24 h day must produce **exactly** the 10 expected alerts (no more, no less) and the expected log lines |
| Index & agent | Structured / time-range / zone / keyword / semantic / hybrid queries; offline agent answers; summary is one sentence |
| Scalability | 3-day test with random traffic in CI; 10k-frame benchmark script |
| Real video | Gemini VLM vs YOLO+BLIP on 3 Pexels clips (manual review, see report) |

## 2. Scenario table (planted in `simulator.default_scenario`)

| Time | Scenario | Expected behaviour | Result |
|---|---|---|---|
| 06:00–08:40 | Owner's white Innova parked, plate sometimes occluded | One track, recognised as known after plate read, no alert | Pass |
| 07:25 / 11:58 | Blue Ford F150 enters, parks, leaves, **returns** | `visit #2` + medium alert "entered 2 times today" at 12:01 | Pass |
| 10:00–12:40 | Gardener (green uniform) in backyard | Logged as *Gardener*, no alert | Pass |
| 13:30 | Wind gust → altitude 64 m | Medium safety alert | Pass |
| 14:00 | Courier + white van | Logged, no alert (daytime) | Pass |
| 15:25 | Visitor rings doorbell | Logged, no alert | Pass |
| 16:20 | **Smoke** near shed | **Critical** alert with emergency recommendation | Pass |
| 17:00 | Dog in backyard | Logged as animal, no alert | Pass |
| 20:00–06:00 | Night guard at front door | Known person within allowed hours → no intrusion alert | Pass |
| 21:00–23:10 | Gate left open | Medium "gate open after hours" at 21:01 | Pass |
| 23:20–00:25 | Person in dark hoodie at gate across 2 patrols | **Critical loitering at 00:01** (dwell 30 min across passes) | Pass |
| 02:25 | Person climbing north fence | Critical fence climbing + high perimeter intrusion | Pass |
| 03:10 | Black sedan, lights off, no plate | High "unidentified vehicle" at 03:31 | Pass |
| 04:00 | Dock charging fault, patrol starts at 27 % | High battery alert, patrol aborted, uncovered zones **not** counted as absences | Pass |
| 05:00 | GPS glitch (+45 m) | High geofence alert | Pass |

## 3. Dynamic-input and emergency tests
* **Noise:** 5 % missed detections, 45 % unreadable plates, synonyms (pickup/truck, F-150/F150, man/figure/individual).
  The parser scores **precision 1.00, recall 0.96** against ground truth (the misses are the deliberately dropped detections).
* **Emergency paths:** smoke (critical), fence climbing (critical), loitering (critical). Each has a recommendation and
  fires once; the agent's briefing always keeps critical alerts first, even after memory compression.
* **Degraded operation:** with no API key, `SecurityAgent(offline=True)` answers with the same tools.
  If the LLM call fails (quota / 5xx) the agent falls back automatically.
* **NL rules:** "unknown person at the north perimeter at night" → validated rule → backtest finds exactly the 02:35 incident.

## 4. Scalability (scripts/benchmark.py, CPU laptop, hash embedder)

| Metric | Value |
|---|---|
| Frames processed | 10,015 (5 days, 15-min patrols, random traffic) |
| Throughput | ~1,350 frames/s (p50 0.36 ms, p99 4.2 ms per frame) |
| Index size | 24.5 MB SQLite |
| `find_objects('truck')` | ~2 ms |
| person 22:00–02:00 | ~8 ms |
| FTS keyword | ~17 ms |
| semantic (10k vectors) | ~3 ms median (first call loads vectors) |
| Agent briefing | 3,995 chars (budget 4,000) with 20 six-hour blocks |

The VLM is the real bottleneck (free tier ≈ 8 requests/min). In production only key frames would go to the VLM:
for example frames where the local detector or motion sees something, or the first frame per zone pass.
Results are cached by image hash.

## 5. Real-video validation
See the report, section "Results". Gemini, YOLO+BLIP and CLIP are compared on the same frames
(`scripts/compare_perceivers.py`).
