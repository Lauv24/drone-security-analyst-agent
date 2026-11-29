# How AI tools were used

The assignment asked me to build with AI assistance and document it honestly. This is that log.

## Tools

| Tool | Role | Cost |
|---|---|---|
| **Claude Code** (Claude Opus, desktop app) | Pair programmer: requirement analysis, architecture, code generation, test writing, debugging, docs | – |
| **Google Gemini** (AI Studio free tier) | *Inside the product*: VLM for real frames, agent LLM, NL→rule conversion, summary polishing | Free |
| **Hugging Face models** – CLIP ViT-B/32, BLIP base; **Ultralytics** YOLOv8n | Local baselines and embeddings | Free, CPU |

## Workflow, step by step

1. **Understanding the brief before coding.** I gave Claude Code the PDF and the email, and told it *not* to start
   until we had understood the problem. It summarised the deliverables and pointed out contradictions and hidden difficulties:
   * the brief asks to *simulate frames as text*, but the scoring talks about *VLMs, CLIP vs BLIP*. **Decision:** support both through one schema.
   * a moving drone cannot detect "loitering" the way a fixed CCTV camera does. **Decision:** dwell is measured across patrol passes.
   * "entered twice" needs identity across time. **Decision:** a tracker with visit counting.
2. **Choosing free tools for my hardware.** Claude Code checked my laptop (8 GB RAM, 2 GB MX330 GPU) and concluded
   that a local VLM was not realistic. That led to: Gemini free tier for the VLM, and CPU-only CLIP/BLIP/YOLO as baselines.
3. **Architecture.** Claude proposed the pipeline (zone → perceive → track → rules → index → memory → agent).
   I reviewed it, and we added coverage-aware departures after discussing the problem of absence evidence.
4. **Code generation** – AI-generated first drafts, which were then reviewed and tested:
   * `simulator.py`: the scenario with planted events, noise and drone faults
   * `perception/text_parser.py`: **AI-generated object detection logic** for text, hardened by tests
   * `config/rules.yaml`: **AI-generated alert rules** derived from the brief's examples, then tuned
   * `tracker.py`, `index.py`, `memory.py`, `agent.py`, `app.py`, plus the tests and benchmark
5. **Debugging with AI.** Real bugs found by running the tests and benchmark, not by reading code:
   * The memory roll-up produced **91** tiny blocks for 4 days. The fix: only compress a 6 h block when all its missions have aged out. Result: **20** blocks for 5 days.
   * **YOLO found 0 cars** in the aerial car-park clip. After looking at the frame, Claude explained that COCO models
     fail on small nadir objects. Raising `imgsz` to 1280 found a few, which became a key finding for the report.
   * `transformers` 5 changed the CLIP return type, and the code was adapted.
   * The free Gemini model was **retired** mid-project (`gemini-2.5-flash` → 404), and the newer Flash models returned 503/504 under load.
     Claude wrote `scripts/probe_models.py`, which found that `gemini-3.5-flash-lite` answers in under 1 s, and switched to it.
     Gemini 3 also returns content blocks instead of strings, so a `msg_text()` helper was added.
   * Clips appended to the video index reused frame ids, which was fixed.
6. **Documentation.** The README, architecture diagrams (Mermaid), testing doc, report and voiceover script were drafted with Claude Code.
   I then edited them to match how I explain the system.

## Impact

* **Speed:** a working, tested system with dashboard, 42 tests and a benchmark in about one day. Solo, I estimate about a week.
* **Quality:** the AI was most valuable *outside* plain code generation, in three ways:
  * questioning the brief
  * suggesting tests that exposed real bugs (exact-alert-set test, scalability test)
  * diagnosing environment problems (model retirement, library API changes)
* **What I still had to own:** the product decisions (free stack, which rules matter, what counts as a false positive),
  checking that outputs make sense, and understanding the code well enough to explain it.

## Where AI was wrong or needed correction
* The first summary-compression logic was subtly wrong; only the benchmark revealed it.
* The first YOLO settings were copied from typical ground-level use and did not work for aerial footage.
* The model name it assumed for Gemini was already retired for new keys. Model availability has to be checked, not assumed.
