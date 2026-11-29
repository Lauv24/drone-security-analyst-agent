"""Build docs/report.pdf from live project data (benchmark, perceiver comparison, agent transcript).

    python scripts/build_report.py [--videos "<drive link>"]
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sqlite3
import sys
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "docs"


def esc(s: str) -> str:
    return html.escape(str(s), quote=False)


def md_inline(s: str) -> str:
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", s)
    return s


def cell(s: str) -> str:
    """Table cell: keep intentional <b>/<i> tags, escape everything else."""
    s = re.sub(r"</?[bi]>|\*\*", "", str(s))     # fpdf2 tables don't support nested inline tags
    return esc(s)


class Report(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Body", "", 8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 6, "Drone Security Analyst Agent - Manav Gandhi - FlytBase AI Engineer assignment", align="R")
            self.ln(8)
            self.set_text_color(0, 0, 0)

    def footer(self):
        self.set_y(-12)
        self.set_font("Body", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 6, f"{self.page_no()}", align="C")


def load_fonts(pdf: FPDF):
    win = Path("C:/Windows/Fonts")
    if (win / "arial.ttf").exists():
        pdf.add_font("Body", "", str(win / "arial.ttf"))
        pdf.add_font("Body", "B", str(win / "arialbd.ttf"))
        pdf.add_font("Body", "I", str(win / "ariali.ttf"))
        pdf.add_font("Body", "BI", str(win / "arialbi.ttf"))
        pdf.add_font("Courier", "", str(win / "consola.ttf")) if (win / "consola.ttf").exists() else None
    else:
        raise SystemExit("Arial TTF not found - run on Windows or edit load_fonts()")


def table(rows, header, widths=None):
    w = widths or [100 // len(header)] * len(header)
    h = "<table width='100%' border='1' cellpadding='3'><thead><tr>" + "".join(
        f"<th width='{x}%'>{esc(c)}</th>" for c, x in zip(header, w)) + "</tr></thead><tbody>"
    for r in rows:
        h += "<tr>" + "".join(f"<td>{cell(c)}</td>" for c in r) + "</tr>"
    return h + "</tbody></table>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="[ADD GOOGLE DRIVE LINK TO DEMO VIDEOS]")
    a = ap.parse_args()

    bench = json.loads((DOCS / "benchmark_results.json").read_text())
    comp = json.loads((DOCS / "perceiver_comparison.json").read_text()) if (DOCS / "perceiver_comparison.json").exists() else []
    transcript = (DOCS / "agent_transcript.md").read_text(encoding="utf-8") if (DOCS / "agent_transcript.md").exists() else ""
    db = sqlite3.connect(ROOT / "data" / "index.db")
    alerts = db.execute("SELECT substr(ts,12,5), severity, message FROM alerts ORDER BY ts_epoch").fetchall()
    events = db.execute("SELECT substr(ts,12,5), message FROM events WHERE name LIKE '%F150%' ORDER BY ts_epoch").fetchall()
    vdb = ROOT / "data" / "video_index.db"
    vframes = []
    if vdb.exists():
        v = sqlite3.connect(vdb)
        vframes = v.execute("SELECT frame_id, mission_id, substr(ts,12,8), caption, image_path FROM frames ORDER BY frame_id").fetchall()
        valerts = v.execute("SELECT substr(ts,12,5), severity, message FROM alerts ORDER BY ts_epoch").fetchall()
    else:
        valerts = []

    pdf = Report(format="A4")
    load_fonts(pdf)
    pdf.set_auto_page_break(True, margin=15)
    pdf.set_margins(16, 14, 16)

    def mc(*a, **k):
        pdf.multi_cell(*a, new_x="LMARGIN", new_y="NEXT", **k)

    def H(html_s):
        pdf.write_html(html_s, tag_styles=None)

    # ------------------------------------------------------------- cover
    pdf.add_page()
    pdf.set_font("Body", "B", 24)
    pdf.ln(30)
    mc(0, 12, "Drone Security Analyst Agent", align="C")
    pdf.set_font("Body", "", 14)
    mc(0, 8, "Prototype report - FlytBase AI Engineer assignment", align="C")
    pdf.ln(6)
    pdf.set_font("Body", "", 12)
    mc(0, 7, "Manav Gandhi\n30 November 2026", align="C")
    pdf.ln(10)
    pdf.image(str(DOCS / "img" / "architecture.png"), x=16, w=178)
    pdf.ln(4)
    pdf.set_font("Body", "", 10)
    mc(0, 5.5, "Code: https://github.com/Lauv24/drone-security-analyst-agent (private; assignments@flytbase.com added)\n"
                           f"Demo videos: {a.videos}", align="C")

    pdf.set_font("Body", "", 10)
    # ------------------------------------------------------------- 1
    pdf.add_page()
    H(f"""
<h1>1. Summary</h1>
<p>I built a working prototype of an analyst agent for a <b>docked patrol drone</b>. It fuses telemetry with video frames
(simulated text descriptions <i>and</i> real aerial video through a free VLM). It produces contextual logs, real-time
security and safety alerts, a frame-by-frame searchable index, a one-sentence day summary, recommendations, and a
conversational agent that answers follow-up questions with frame-level evidence.</p>
<ul>
<li>On a simulated 24 h patrol day (48 patrols, 995 frames) the system raises <b>exactly the 10 expected alerts and zero false
alarms</b>. This is asserted by an end-to-end test; 42 tests pass in total.</li>
<li>It produces the brief's examples: <i>"Blue Ford F150 entered 2 times today"</i> and <i>"Person in dark hoodie loitering at
main gate, 00:01"</i>.</li>
<li>Scalability: <b>{bench['frames']:,} frames</b> processed at <b>{bench['throughput_fps']:,.0f} frames/s</b> on a laptop CPU.
Queries run in milliseconds, and the agent's context stays under 4,000 characters however long the footage is.</li>
<li>The stack is entirely free: Gemini free tier (VLM + agent), plus local CLIP, BLIP and YOLOv8n on CPU. Everything also runs fully offline.</li>
</ul>

<h1>2. Understanding the problem - and questioning the brief</h1>
<p>Before writing code I analysed what is different about a <b>patrolling drone</b> compared with fixed CCTV. Those differences
drove every design decision:</p>
""")
    H(table([
        ["Drone sees each zone ~30 s per patrol", "\"Not seen\" is not \"gone\": an object only <b>departs</b> after its zone was observed twice without it (coverage-aware tracking)"],
        ["Loitering cannot be seen in one view", "Dwell time is accumulated <b>across patrol passes</b> per identity (23:31 -> 00:01 = 30 min)"],
        ["Location changes every frame", "<b>Telemetry decides the zone</b> (GPS -> polygon); the VLM prompt also receives zone, time and camera mode"],
        ["\"Entered twice today\" is a day-level fact", "Persistent <b>re-identification</b> + visit counting; plates read later enrich the track"],
        ["Runs every day on an edge box with free quotas", "SQLite single-file index, local fallbacks, VLM caching, <b>bounded hierarchical memory</b>"],
    ], ["Reality", "Design consequence"], [38, 62]))
    H("""
<p><b>Contradiction in the brief.</b> The development section says to <i>simulate frames with text descriptions</i>, while
the submission and scoring sections ask for <i>VLM scripts, CLIP vs BLIP, meaningful frame descriptions</i>. Rather than
choosing one, I made every perceiver (text parser, Gemini VLM, YOLO+BLIP) emit the <b>same structured Detection schema</b>.
The simulated path gives exact ground truth for testing; the real-video path shows the VLM. Everything downstream is shared.</p>

<h2>Assumptions</h2>
<ul>
<li>One fixed property with known zones (config/property.yaml). The drone flies a fixed route every 30 min (configurable), 3 frames per zone.</li>
<li>Real clips (Pexels, free licence) have no telemetry, so it is synthesised by mapping the clip onto a zone and a clock time. A real dock would join MAVLink/SRT telemetry by timestamp.</li>
<li>Owner-provided allow-lists: the owner's car plate, and the gardener / night guard by uniform and allowed hours.</li>
<li>"Today" means the patrol day (06:00 -> 06:00), so 00:01 belongs to the same night as 23:31.</li>
<li>Hardware: 8 GB RAM laptop with a 2 GB GPU, so no local VLM. Free API tiers only.</li>
</ul>

<h1>3. Feature spec</h1>
<p><b>Value to the property owner:</b> "Your drone doesn't just record - it understands, remembers and warns." Specifically:
faster response through real-time alerts with recommended actions; a memory of the property (who and what came, when, how often);
footage searchable in plain English; and fewer false alarms through allow-lists, time windows and rule backtesting.</p>
""")
    H(table([
        ["R1 Contextual logging", "Every detection is placed in time and zone and linked to a persistent identity; arrivals, moves and departures are logged", "\"Blue Ford F150 spotted at main gate (visit #2), 12:01.\""],
        ["R2 Real-time rule alerts", "Severity, de-duplication per object-visit, recommendation; time windows across midnight, dwell, visits, known/unknown, hazards, drone telemetry", "Exactly 10 expected alerts, 0 for benign actors"],
        ["R3 Queryable index + agent", "Query by time, object, zone, keyword, meaning; agent answers with frame ids; summary + follow-ups", "\"show all truck events\" -> only the F150, 2 visits"],
    ], ["Requirement", "Definition", "Acceptance (tested)"], [22, 50, 28]))

    # ------------------------------------------------------------- 4 architecture
    pdf.add_page()
    H("<h1>4. Architecture</h1>")
    pdf.image(str(DOCS / "img" / "architecture.png"), w=178)
    H("""
<p>Each frame flows through: <b>zone resolver</b> (telemetry) -> <b>perceiver</b> -> <b>tracker</b> -> <b>rule engine</b> ->
<b>index + memory</b>. The <b>agent</b> sits on top of the index. Every stage is a small swappable module. The pipeline is a plain
<font face='Courier'>process(frame)</font> call, exactly as a live stream would be consumed on the dock. Full diagrams
(sequence, ER schema, agent, deployment) are in <font face='Courier'>docs/ARCHITECTURE.md</font>. I used AI (Claude Code)
to propose this architecture and then challenged it; coverage-aware departures and cross-pass dwell were added during that review.</p>
<h2>Key design decisions</h2>
""")
    H(table([
        ["One Detection schema for all perceivers", "Simulation and real video share 100% of tracking, rules, index and agent code; each piece can be tested in isolation"],
        ["Coverage-aware tracker", "Prevents false \"left / re-entered\" events when the drone simply did not look; enables visit counts and cross-pass dwell"],
        ["Attribute-compatibility re-ID", "plate > make/model/colour > type; missing fields never conflict, contradictions do; tracks are enriched over time"],
        ["Declarative YAML rules", "Policy changes without code; once per (rule, object, visit); telemetry rules with cooldown"],
        ["NL rule builder + backtest", "Owners type rules in English; the LLM output is validated by a Pydantic schema, then replayed over today's index before going live"],
        ["SQLite + FTS5 + vector BLOBs", "One file, no server, fits an edge computer; structured, keyword, semantic and hybrid (RRF) queries"],
        ["Tool-calling agent + hierarchical memory", "LLM never sees raw frames; context bounded; answers cite frame ids; offline router fallback"],
    ], ["Decision", "Reason"], [32, 68]))

    # ------------------------------------------------------------- 5 models
    pdf.add_page()
    H("""
<h1>5. Model selection - VLM, CLIP vs BLIP, YOLO</h1>
<p>I compared four free options on the <b>same real frames</b> (scripts/compare_perceivers.py):</p>
""")
    if comp:
        rows = [[r["image"].replace("_0", " #").replace(".jpg", ""),
                 f"{r['gemini_caption'][:150]} (<b>{r['gemini_objects']} objects</b>)",
                 r["blip_caption"][:80], f"{r['yolo'][:60]} ({r['yolo_objects']})", f"{r['clip_zero_shot']}"] for r in comp[:7]]
        H(table(rows, ["Frame", "Gemini Flash-Lite (structured)", "BLIP base", "YOLOv8n", "CLIP zero-shot"], [13, 37, 18, 16, 16]))
    H("""
<ul>
<li><b>Gemini 3.5 Flash-Lite (free tier)</b> gives the most security-relevant output: counts, colours, vehicle types, people,
and even a make/model (a grey Land Rover Defender in the house clip). Its structured output plugs directly into the tracker.
Chosen as the main VLM.</li>
<li><b>BLIP</b> produces fluent but generic captions ("a parking lot"). It gives no attributes and no counts, so it is not enough for security logs.</li>
<li><b>YOLOv8n (COCO)</b> is free, fast and private, but it <b>largely fails on nadir aerial views</b>. In the busy car park
(~300 cars) it found <b>0 cars at the default 640 px</b>, and only 1-4 per frame at 1280 px, because cars are a few pixels wide.
It does better on the lower-altitude house clip. A production system needs a detector fine-tuned on aerial data (VisDrone / DOTA)
or an open-vocabulary detector.</li>
<li><b>Honest limitation of the VLM:</b> Gemini describes dense scenes well ("crowded parking lot, a few pedestrians") but lists
<i>representative</i> objects rather than counting every car. Exact counting is a detector's job; scene understanding and
attributes are the VLM's job. The two are complementary.</li>
<li><b>CLIP vs BLIP:</b> they solve different problems. BLIP <i>generates</i> text; CLIP <i>embeds</i> text and images in one space.
I use <b>CLIP for retrieval</b>: a typed query finds real frames by their pixels and simulated frames by their descriptions, and the
zero-shot scene labels above are a free sanity check. The VLM does the understanding, CLIP does the search.</li>
<li><b>Model availability is itself a risk.</b> During the project <font face='Courier'>gemini-2.5-flash</font> returned 404 for new keys,
and the newest Flash models returned 503/504 under load. A probe script selects a model that responds, and all LLM calls have offline fallbacks.</li>
</ul>
<h2>Why this agent design?</h2>
<p>A LangChain tool-calling agent (<font face='Courier'>create_agent</font>) with 8 narrow tools over the index
(search_frames, find_objects, list_alerts, object_history, zone_activity, timeline, objects_overview, drone_status).
The system prompt contains a <b>compressed briefing</b> from the hierarchical memory instead of the raw log. This keeps the
context bounded, grounds every claim in SQL results with frame ids, and makes the same tools usable by an offline
keyword router when no LLM is available. Conversation history keeps only question/answer pairs (the last 12 messages), so
follow-up questions work without tool chatter filling the context.</p>
""")
    pdf.image(str(DOCS / "img" / "memory.png"), w=178)

    # ------------------------------------------------------------- 6 results
    pdf.add_page()
    H("<h1>6. Results</h1><h2>6.1 Logs and alerts - simulated patrol day</h2><p>Blue F150 event log (identity across patrols):</p>")
    H(table([[t, m] for t, m in events], ["Time", "Log"], [12, 88]))
    H("<p>All alerts of the day (nothing else fired - the gardener, courier, visitor, dog, night guard and owner's car were logged only):</p>")
    H(table([[t, s.upper(), m] for t, s, m in alerts], ["Time", "Severity", "Alert"], [10, 13, 77]))

    if vframes:
        H("<h2>6.2 Real video - Gemini frame descriptions</h2>")
        shown = {}
        for fid, mid, ts, cap, img in vframes:
            if shown.get(mid, 0) >= 2 or not img or not Path(img).exists():
                continue
            shown[mid] = shown.get(mid, 0) + 1
            y = pdf.get_y()
            if y > 230:
                pdf.add_page(); y = pdf.get_y()
            pdf.image(img, x=16, y=y, w=55)
            pdf.set_xy(75, y)
            pdf.set_font("Body", "", 9)
            mc(119, 4.8, f"{mid}  |  frame {fid}  |  {ts}\n{cap[:420]}")
            pdf.set_y(max(pdf.get_y(), y + 33) + 3)
        if valerts:
            H("<p>Alerts raised on the real clips (night clip mapped to the main gate at 23:59):</p>")
            H(table([[t, s.upper(), m] for t, s, m in valerts[:8]], ["Time", "Severity", "Alert"], [10, 13, 77]))
            H(f"<p><b>Lesson:</b> a public car park mapped onto a private property's gate is a worst case. Every vehicle is "
              f"'unknown', so the rules raised {len(valerts)} alerts in 36 seconds of footage, and motorcycles without a colour "
              "could not be re-identified. The rules behave as specified, but the right product behaviour is <b>aggregation</b> "
              "(\"9 unidentified vehicles at main gate\") plus appearance-based re-ID. Both are listed as next steps.</p>")

    if transcript:
        pdf.add_page()
        H("<h2>6.3 Agent - summary, recommendations and follow-up questions (real Gemini output)</h2>")
        body = transcript.split("## One-sentence summary", 1)[-1]
        for block in body.split("\n\n"):
            b = block.strip()
            if not b or b == "---":
                continue
            if b.startswith("## "):
                H(f"<h3>{esc(b[3:])}</h3>")
            elif b.startswith("- "):
                H("<ul>" + "".join(f"<li>{md_inline(l[2:])}</li>" for l in b.splitlines() if l.startswith("- ")) + "</ul>")
            else:
                H(f"<p>{md_inline(b).replace(chr(10), '<br>')}</p>")

    # ------------------------------------------------------------- 7 testing
    pdf.add_page()
    qv = [v[0] for v in bench["query_ms (median, max)"].values()]   # medians in insertion order
    H(f"""
<h1>7. Testing and scalability</h1>
<p><b>42 pytest tests</b> (about 6 s, offline, deterministic) across parser, tracker, rules, end-to-end, index, agent, NL rules,
memory and scalability. The most important is <b>test_exact_expected_alerts_and_no_false_positives</b>: the full day must
produce exactly the 10 expected (rule, time) pairs. The parser scores <b>precision 1.00 / recall 0.96</b> against simulator ground truth.
The simulator deliberately injects 5% missed detections, 45% unreadable plates and synonym-rich phrasing.</p>
<p>Emergency and dynamic scenarios covered: smoke (critical), fence climbing (critical), midnight loitering across patrols,
gate left open, unknown vehicle at night, dock charging fault that aborts a patrol (uncovered zones are not counted as absences),
GPS glitch (geofence breach), altitude spike, LLM unavailable (offline fallback).</p>
""")
    H(table([
        ["Frames / days", f"{bench['frames']:,} / {bench['days']:.0f} (15-min patrols + random traffic)"],
        ["Throughput", f"{bench['throughput_fps']:,.0f} frames/s (p50 {bench['per_frame_ms_p50']} ms, p99 {bench['per_frame_ms_p99']} ms)"],
        ["Index", f"{bench['db_mb']} MB SQLite, {bench['index']['detections']:,} detections, {bench['index']['tracks']} tracks, {bench['index']['alerts']} alerts"],
        ["find_objects('truck')", f"{qv[0]} ms"],
        ["person 22:00-02:00", f"{qv[1]} ms"],
        ["FTS keyword / semantic / hybrid", f"{qv[3]} / {qv[4]} / {qv[5]} ms"],
        ["Agent briefing", f"{bench['briefing_chars']} chars with {bench['memory_blocks']} six-hour blocks"],
    ], ["Metric", "Value"], [30, 70]))
    H("""
<p>The real bottleneck is the cloud VLM (free tier about 8 requests/min, a few seconds per frame). In production only key frames
would be sent: frames where motion or the local detector fires, or the first frame per zone pass. Results are cached by image hash.</p>

<h1>8. What is novel here</h1>
<ul>
<li><b>Coverage-aware absence:</b> departure requires the zone to be observed, not just elapsed time. This makes visit counting and
cross-pass loitering correct for a <i>moving</i> camera.</li>
<li><b>Telemetry-aware VLM prompting + structured output</b> into a schema shared with the simulator.</li>
<li><b>Natural-language rules with backtesting:</b> "alert me if an unknown person is at the north perimeter at night" -> validated rule
-> "would have fired once, at 02:35". This turns alert tuning into an evidence-based loop.</li>
<li><b>Hierarchical memory</b> that keeps the agent's context constant over days of footage, with critical alerts pinned.</li>
<li><b>Exact-alert-set testing</b> against planted ground truth, so false positives are caught as regressions.</li>
<li>Drone <b>safety</b> (battery, geofence, altitude) handled by the same rule engine as security.</li>
</ul>

<h1>9. What I would do with more time</h1>
<ul>
<li>Aerial-trained detection (YOLO fine-tuned on VisDrone/DOTA) or open-vocabulary detection (Grounding-DINO / OWL-ViT) on the edge;
VLM only on key frames.</li>
<li>Appearance re-ID: CLIP embeddings of object crops plus position, for crowded scenes where colour/type alone merges look-alikes.</li>
<li>Real telemetry (MAVLink/SRT) and RTSP ingest; closed-loop actions (hover, re-inspect a zone, follow a target) triggered by alerts.</li>
<li>Video summarisation per patrol with key-frame thumbnails; a stronger VLM (Gemini Pro / Flash when capacity allows) for night/IR footage.</li>
<li>Alert delivery (push/SMS), guard acknowledgement and feedback, and learning rule thresholds from that feedback.</li>
<li>Multi-day memory: "this F150 also came last Tuesday" - day summaries already exist and only need a weekly roll-up.</li>
</ul>

<h1>10. How AI tools assisted</h1>
<ul>
<li><b>Claude Code</b> was my pair programmer throughout. It read the PDF with me and pointed out the text-simulation vs VLM
contradiction and the loitering-on-a-moving-drone problem; checked my hardware and recommended a free cloud VLM instead of a local one;
proposed the architecture, which I reviewed; and generated first drafts of the simulator, <b>text detection logic</b>, <b>alert rules
YAML</b>, tracker, index, agent, dashboard and tests.</li>
<li>Most valuable was AI-assisted <b>debugging from evidence</b>:
  <ul>
  <li>the benchmark revealed that memory compression produced 91 tiny blocks (fixed to 20);</li>
  <li>a frame inspection explained why YOLO found 0 cars in aerial footage;</li>
  <li>a probe script handled the Gemini model retirement and 503/504 overloads;</li>
  <li>the code was adapted to library API changes (transformers 5, Gemini 3 content blocks).</li>
  </ul></li>
<li><b>Gemini</b> is used inside the product: VLM, agent LLM, NL->rule conversion and summary wording.</li>
<li>Example: "Claude Code generated the LangChain agent and tools; I changed the design so the LLM receives a compressed briefing
instead of the raw log, and the history keeps only Q/A pairs."</li>
<li>What I had to own: product decisions (free stack, which incidents matter, what counts as a false positive), validating outputs,
and understanding the code well enough to explain and defend it.</li>
</ul>
""")
    H(f"<h1>11. Videos</h1><p>Demo videos with voiceover: <b>{esc(a.videos)}</b></p><ol>"
      "<li>Problem framing, architecture, simulated patrol day with live logs and alerts</li>"
      "<li>Real video through the Gemini VLM; Gemini vs BLIP vs YOLO vs CLIP</li>"
      "<li>Frame index queries, agent Q&amp;A with follow-ups, summary and recommendations (context management)</li>"
      "<li>Tests and the 10k-frame scalability benchmark</li>"
      "<li>Innovative features: dashboard live replay, object timeline, NL rule + backtest</li></ol>")

    out = DOCS / "report.pdf"
    pdf.output(str(out))
    print("wrote", out, f"({pdf.page_no()} pages)")


if __name__ == "__main__":
    main()
