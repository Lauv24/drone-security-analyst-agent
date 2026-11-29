"""Render the 5 demo videos (1920x1080 H.264) + a timestamped voiceover script.

Inputs: real CLI output captured by scripts/capture_demo.ps1 (videos/raw), dashboard recordings from
scripts/record_dashboard.py (videos/dash), real Gemini frames (data/video_index.db), diagrams (docs/img).

    python scripts/make_videos.py            -> videos/video1..5.mp4 + my_notes/VOICEOVER_TIMED.md
    python scripts/make_videos.py 3          -> only video 3
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RAW, DASH, OUT = ROOT / "videos" / "raw", ROOT / "videos" / "dash", ROOT / "videos"
W, H, FPS = 1920, 1080, 25
WPS = 2.3            # assumed speaking rate (words / second) for sizing segments
# Optional per-segment durations fitted to the recorded voice (written by scripts/voice_pipeline.py)
_DUR = ROOT / "my_notes" / "voice" / "clean" / "durations.json"
DUR_OVERRIDE = json.loads(_DUR.read_text()) if _DUR.exists() else {}

BG, PANEL, FG, DIM = (17, 20, 28), (28, 33, 45), (226, 232, 240), (130, 140, 160)
ACC, GREEN, RED, YEL, CYAN, ORANGE = (96, 165, 250), (74, 222, 128), (248, 113, 113), (250, 204, 21), (103, 232, 249), (251, 146, 60)


def F(size, kind="sans", bold=False):
    names = {"sans": ["segoeuib.ttf" if bold else "segoeui.ttf", "arialbd.ttf" if bold else "arial.ttf"],
             "mono": ["consolab.ttf" if bold else "consola.ttf", "cour.ttf"]}[kind]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default()


MONO, MONOB = F(21, "mono"), F(21, "mono", True)


# =============================================================== segments
@dataclass
class Seg:
    sid: str
    title: str
    say: str
    min_dur: float = 6.0

    @property
    def dur(self) -> float:
        if self.sid in DUR_OVERRIDE:
            return DUR_OVERRIDE[self.sid]
        return max(self.min_dur, len(self.say.split()) / WPS + 2.5)

    def frames(self):
        raise NotImplementedError


def chrome(img: Image.Image, seg: Seg, video_title: str):
    """Top bar + bottom caption with the segment id used to sync the voiceover."""
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 54), fill=(10, 12, 18))
    d.text((28, 12), "Drone Security Analyst Agent", font=F(24, bold=True), fill=FG)
    d.text((400, 15), video_title, font=F(21), fill=DIM)
    d.text((W - 260, 15), "Manav Gandhi · FlytBase", font=F(20), fill=DIM)
    d.rectangle((0, H - 64, W, H), fill=(10, 12, 18))
    d.rounded_rectangle((24, H - 52, 104, H - 12), radius=8, fill=ACC)
    tw = d.textlength(seg.sid, font=F(24, bold=True))
    d.text((64 - tw / 2, H - 49), seg.sid, font=F(24, bold=True), fill=(10, 12, 18))
    d.text((124, H - 50), seg.title, font=F(26), fill=FG)
    return img


class Title(Seg):
    def __init__(self, sid, title, big, sub, say, min_dur=7):
        super().__init__(sid, title, say, min_dur)
        self.big, self.sub = big, sub

    def frames(self, vt):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((140, 360), self.big, font=F(76, bold=True), fill=FG)
        y = 480
        for ln in self.sub.split("\n"):
            d.text((144, y), ln, font=F(36), fill=ACC if y == 480 else DIM)
            y += 52
        d.rectangle((140, 330, 260, 338), fill=ACC)
        yield from hold(chrome(img, self, vt), self.dur)


class Bullets(Seg):
    def __init__(self, sid, title, heading, items, say, min_dur=8, image=None):
        super().__init__(sid, title, say, min_dur)
        self.heading, self.items, self.image = heading, items, image

    def frames(self, vt):
        n = len(self.items)
        reveal = min(self.dur * 0.6, n * 2.5)
        last = None
        for k in range(1, n + 1):
            img = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(img)
            d.text((100, 100), self.heading, font=F(50, bold=True), fill=FG)
            y = 200
            maxw = 1700 if not self.image else 1000
            for i, it in enumerate(self.items[:k]):
                head, _, rest = it.partition("|")
                d.ellipse((104, y + 16, 118, y + 30), fill=ACC)
                lines = textwrap.wrap(head.strip(), width=int(maxw / 17))
                for ln in lines:
                    d.text((140, y), ln, font=F(32, bold=bool(rest)), fill=FG)
                    y += 44
                if rest:
                    for ln in textwrap.wrap(rest.strip(), width=int(maxw / 15)):
                        d.text((140, y), ln, font=F(28), fill=DIM)
                        y += 38
                y += 18
            if self.image:
                im = Image.open(self.image).convert("RGB")
                im.thumbnail((720, 760))
                img.paste(im, (1140, 190))
            last = chrome(img, self, vt)
            yield from hold(last, reveal / n)
        yield from hold(last, self.dur - reveal)


class Picture(Seg):
    def __init__(self, sid, title, path, say, min_dur=8, heading=None):
        super().__init__(sid, title, say, min_dur)
        self.path, self.heading = path, heading

    def frames(self, vt):
        img = Image.new("RGB", (W, H), BG)
        im = Image.open(self.path).convert("RGB")
        top = 70 if not self.heading else 140
        im.thumbnail((W - 120, H - top - 90))
        if self.heading:
            ImageDraw.Draw(img).text((60, 70), self.heading, font=F(44, bold=True), fill=FG)
        img.paste(im, ((W - im.width) // 2, top + (H - top - 80 - im.height) // 2))
        yield from hold(chrome(img, self, vt), self.dur)


class Gallery(Seg):
    """Real frames with their Gemini captions."""
    def __init__(self, sid, title, items, say, min_dur=10):
        super().__init__(sid, title, say, min_dur)
        self.items = items     # [(image_path, header, caption)]

    def frames(self, vt):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((60, 72), "Real Pexels frames  ->  Gemini 3.5 Flash-Lite (free) structured description", font=F(38, bold=True), fill=FG)
        cw, ch = 880, 400
        for i, (p, hdr, cap) in enumerate(self.items[:4]):
            x, y = 60 + (i % 2) * (cw + 60), 140 + (i // 2) * (ch + 20)
            im = Image.open(p).convert("RGB")
            im.thumbnail((420, 300))
            d.rounded_rectangle((x, y, x + cw, y + ch - 10), radius=12, fill=PANEL)
            img.paste(im, (x + 14, y + 14))
            d.text((x + 450, y + 16), hdr, font=F(22, bold=True), fill=ACC)
            yy = y + 52
            for ln in textwrap.wrap(cap, 34)[:12]:
                d.text((x + 450, yy), ln, font=F(23), fill=FG)
                yy += 29
        yield from hold(chrome(img, self, vt), self.dur)


class Table(Seg):
    def __init__(self, sid, title, heading, header, rows, widths, say, min_dur=10, font=22):
        super().__init__(sid, title, say, min_dur)
        self.heading, self.header, self.rows, self.widths, self.fs = heading, header, rows, widths, font

    def frames(self, vt):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((60, 72), self.heading, font=F(40, bold=True), fill=FG)
        x0, y = 60, 140
        f, fb = F(self.fs), F(self.fs, bold=True)
        cpp = self.fs * 0.5
        xs = [x0]
        for wpx in self.widths:
            xs.append(xs[-1] + wpx)
        d.rectangle((x0, y, xs[-1], y + 46), fill=(37, 99, 235))
        for i, h in enumerate(self.header):
            d.text((xs[i] + 10, y + 10), h, font=fb, fill=(255, 255, 255))
        y += 46
        for r, row in enumerate(self.rows):
            wrapped = [textwrap.wrap(str(c), max(8, int((self.widths[i] - 20) / cpp))) for i, c in enumerate(row)]
            hgt = max(len(wl) for wl in wrapped) * (self.fs + 7) + 16
            d.rectangle((x0, y, xs[-1], y + hgt), fill=PANEL if r % 2 == 0 else (22, 26, 36))
            for i, wl in enumerate(wrapped):
                yy = y + 8
                for ln in wl:
                    d.text((xs[i] + 10, yy), ln, font=f, fill=FG)
                    yy += self.fs + 7
            y += hgt
        yield from hold(chrome(img, self, vt), self.dur)


def colour(line: str):
    s = line.strip()
    if s.startswith("ALERT CRITICAL") or "[CRITICAL]" in s:
        return (255, 255, 255), (153, 27, 27)
    if s.startswith("ALERT HIGH"):
        return RED, None
    if s.startswith("ALERT MEDIUM"):
        return YEL, None
    if s.startswith("LOG"):
        return GREEN, None
    if s.startswith("->") or s.startswith("tools:"):
        return DIM, None
    if s.startswith("#") and re.match(r"#\d{5}", s):
        return (150, 160, 180), None
    if s.startswith(("you>", "PS ", "$ ")):
        return CYAN, None
    if s.startswith("agent>"):
        return GREEN, None
    if "PASSED" in s:
        return GREEN, None
    if s[:1] in "┌├└│┃┏┡╭":
        return (186, 230, 253), None
    if s.startswith(("One-sentence", "Recommendations", "Generated rule", "Backtest")):
        return ACC, None
    return FG, None


class Term(Seg):
    """Terminal playback of real captured output: types the command, then streams lines."""
    def __init__(self, sid, title, cmd, lines, say, min_dur=8, lps=6.0, highlight=None):
        super().__init__(sid, title, say, min_dur)
        self.cmd, self.lines, self.lps, self.hl = cmd, lines, lps, highlight

    def render(self, typed: str, shown: list[str], vt):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((30, 72, W - 30, H - 80), radius=14, fill=(12, 14, 20))
        for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
            d.ellipse((52 + i * 28, 88, 68 + i * 28, 104), fill=c)
        d.text((150, 84), "PowerShell — flytbase-drone-agent", font=F(20), fill=DIM)
        maxl = (H - 80 - 130) // 27
        body = [("PS> " + typed, True)] + [(l, False) for l in shown]
        body = body[-maxl:]
        y = 122
        for txt, is_cmd in body:
            fg, bg = (CYAN, None) if is_cmd else colour(txt)
            if self.hl and not is_cmd and re.search(self.hl, txt):
                bg = bg or (30, 58, 138)
            if bg:
                d.rectangle((44, y - 2, W - 44, y + 25), fill=bg)
            d.text((54, y), txt[:162], font=MONOB if is_cmd else MONO, fill=fg)
            y += 27
        return chrome(img, self, vt)

    def frames(self, vt):
        tchars = max(1, len(self.cmd))
        type_t = min(2.5, tchars * 0.045)
        n = int(type_t * FPS)
        for i in range(n):
            yield self.render(self.cmd[: int(tchars * (i + 1) / n)], [], vt)
        stream_t = min(len(self.lines) / self.lps, max(1.0, self.dur - type_t - 2))
        per = stream_t / max(1, len(self.lines))
        last = None
        acc = 0.0
        for k in range(1, len(self.lines) + 1):
            last = self.render(self.cmd, self.lines[:k], vt)
            acc += per
            while acc >= 1 / FPS:
                yield last
                acc -= 1 / FPS
        last = last or self.render(self.cmd, [], vt)
        yield from hold(last, max(0, self.dur - type_t - stream_t))


class Clip(Seg):
    """Insert a recorded dashboard clip (webm), trimmed; holds last frame if narration is longer."""
    def __init__(self, sid, title, path, start, say, min_dur=8, length=None, speed=1.0):
        super().__init__(sid, title, say, min_dur)
        self.path, self.start, self.length, self.speed = path, start, length, speed

    def frames(self, vt):
        if not Path(self.path).exists():
            img = Image.new("RGB", (W, H), BG)
            ImageDraw.Draw(img).text((100, 500), f"[missing clip {Path(self.path).name}]", font=F(40), fill=RED)
            yield from hold(chrome(img, self, vt), self.dur)
            return
        start = self.start
        if start < 0:                                   # negative = seconds from the end of the clip
            start = max(0.0, imageio_ffmpeg.count_frames_and_secs(str(self.path))[1] + start)
        gen = imageio_ffmpeg.read_frames(str(self.path), input_params=["-ss", f"{start:.2f}"],
                                         output_params=["-vf", f"setpts=PTS/{self.speed},fps={FPS},scale={W}:{H - 118}"])
        meta = next(gen)
        n_total = int(self.dur * FPS)
        max_clip = int((self.length or 1e9) * FPS)
        last = None
        k = 0
        for raw in gen:
            if k >= min(n_total, max_clip):
                break
            fr = Image.frombytes("RGB", (W, H - 118), raw)
            img = Image.new("RGB", (W, H), BG)
            img.paste(fr, (0, 54))
            last = chrome(img, self, vt)
            yield last
            k += 1
        gen.close()
        if last is not None:
            yield from hold(last, (n_total - k) / FPS)


def hold(img, seconds):
    for _ in range(max(0, int(round(seconds * FPS)))):
        yield img


# =============================================================== data helpers
def raw(name) -> list[str]:
    lines = (RAW / f"{name}.txt").read_text(encoding="utf-8-sig").splitlines()
    out = []
    for l in lines:
        if not l.strip():
            continue
        starts = ("#", "LOG", "ALERT", "->", " ", "┌", "├", "└", "│", "{", "}", "Processed", "Simulated", "agent", "tools",
                  "One-", "Recomm", "Generated", "Backtest", "-", "tests", "=", "Q", "A:", "provider", "\"", "[")
        if out and not l.startswith(starts) and out[-1].startswith("#"):
            out[-1] += " " + l.strip()             # re-join soft-wrapped caption
        else:
            out.append(l.rstrip())
    return out


def run_window(lines, t0, t1):
    """Excerpt of the pipeline run between two HH:MM:SS (frame line + following LOG/ALERT lines)."""
    out, on = [], False
    for l in lines:
        m = re.match(r"#\d{5} (\d\d:\d\d:\d\d)", l)
        if m:
            on = t0 <= m.group(1) <= t1 if t0 <= t1 else (m.group(1) >= t0 or m.group(1) <= t1)
        if on:
            out.append(re.sub(r"\s{2,}", "  ", l) if l.startswith("#") else l)
    return out


def transcript_qas():
    t = (ROOT / "docs" / "agent_transcript.md").read_text(encoding="utf-8")
    qas = re.findall(r"\*\*Q:\*\* (.+?)\n\n_tools: (.+?) · .+?_\n\n\*\*A:\*\* (.+?)\n\n---", t, re.S)
    return qas


def chat_lines(qas):
    out = []
    for q, tools, a in qas:
        out.append(f"you> {q}")
        out.append(f"tools: {tools}")
        a = re.sub(r"\*\*(.+?)\*\*", r"\1", a)
        for para in a.split("\n"):
            para = para.strip()
            if not para:
                continue
            wrapped = textwrap.wrap(para, 150) or [""]
            out.append("agent> " + wrapped[0] if not out[-1].startswith(("agent>", "  ")) else "  " + wrapped[0])
            out += ["  " + w for w in wrapped[1:]]
        out.append("")
    return out


def gemini_gallery():
    db = sqlite3.connect(ROOT / "data" / "video_index.db")
    rows = db.execute("SELECT frame_id, mission_id, substr(ts,12,8), caption, image_path FROM frames ORDER BY frame_id").fetchall()
    by: dict[str, list] = {}
    for r in rows:
        if r[4] and Path(r[4]).exists():
            by.setdefault(r[1], []).append(r)
    pick = []
    for mid, rs in by.items():
        chosen = [rs[-1]] if "house" in mid else [rs[1]] if "busy" in mid else [rs[0], rs[4]]
        for fid, _, ts, cap, img in chosen:
            objs = [r[0] for r in db.execute("SELECT DISTINCT name FROM detections WHERE frame_id=?", (fid,))][:5]
            pick.append((img, f"{mid.replace('VID-', '')} · {ts}", cap + "  Objects: " + ", ".join(objs)))
    return pick[:4]


# =============================================================== the 5 videos
def videos():
    run = raw("v1_run")
    comp = json.loads((ROOT / "docs" / "perceiver_comparison.json").read_text())
    qas = transcript_qas()
    bench = json.loads((ROOT / "docs" / "benchmark_results.json").read_text())
    V = {}

    V[1] = ("Video 1 · Problem, design and the pipeline", [
        Title("1.1", "Introduction", "Drone Security Analyst Agent", "Video 1 — Problem, design and the pipeline in action\nManav Gandhi · FlytBase AI Engineer assignment",
              "Hello, I am Manav Gandhi, and this is my submission for the FlytBase AI Engineer assignment, the Drone Security Analyst Agent. "
              "A docked drone patrols one property every day and sends telemetry and video. My agent logs what it sees with context, raises "
              "real time alerts, indexes every frame for search, and answers questions like a security analyst."),
        Bullets("1.2", "Why a drone is not a CCTV camera", "A patrolling drone is not a CCTV camera", [
            "It sees each zone for ~30 s per patrol | So 'not seen' does not mean 'gone'. An object leaves only after its zone was observed twice without it.",
            "Loitering can't be seen in one view | Dwell time is measured across patrol passes: 23:31 and 00:01 = 30 minutes on site.",
            "Location changes every frame | Telemetry (GPS) decides the zone, not the image.",
            "'Entered twice today' is a day-level fact | Needs identity across patrols: re-identification + visit counting.",
        ], "Before writing any code, I spent time on the problem itself, because a drone is not a CCTV camera. First, the drone sees each zone only "
           "for about thirty seconds in every patrol. So if I don't see a car, it does not mean the car has left, maybe I simply did not look there. "
           "So my tracker says an object has left only when the drone actually looked at that zone and did not find it, two times. Second, loitering. "
           "A patrolling drone never sees a person standing for ten minutes in one view. So I measure dwell time across patrol passes. Third, the "
           "location must come from telemetry, from GPS, not from the image. And fourth, entered twice today needs identity across the whole day."),
        Picture("1.3", "Architecture", ROOT / "docs/img/architecture.png",
                "This is the architecture. Telemetry gives the zone. The frame goes to a perceiver. It can be the text parser for simulated frames, "
                "the Gemini vision model for real video, or a fully local YOLO plus BLIP model. All three give the same structured detection, so "
                "everything after that is common: the tracker, the rule engine with YAML rules, the frame index in SQLite, the hierarchical memory, "
                "and the LangChain agent on top. The CLI and the Streamlit dashboard sit on the agent."),
        Term("1.4", "Simulate one patrol day", "python -m drone_agent simulate", raw("v1_simulate"),
             "Now let me run it. The simulator creates one full patrol day: forty eight patrols, about one thousand frames, each with telemetry. "
             "I have planted real situations: a blue Ford F150 that comes twice, a gardener, a courier, smoke, a person loitering at midnight, "
             "a fence climber, and drone faults like low battery and a GPS glitch."),
        Term("1.5", "Morning: blue Ford F150 arrives", "python -m drone_agent run --show-frames", run_window(run, "07:25:00", "08:03:50"),
             "Each grey line is one frame: frame number, time, mission, zone, altitude, battery and the description. Green lines are logs. "
             "At 7:31 the Blue Ford F150 is spotted at the main gate, and at 8:02 the tracker knows it is the same truck, now moved to the garage, "
             "even when the number plate is not readable in every frame.", lps=9, highlight=r"F150"),
        Term("1.6", "Noon: the same truck comes back", "python -m drone_agent run --show-frames  (continued)", run_window(run, "09:31:00", "12:03:00")[-30:],
             "Around ten o'clock, the garage was observed twice without the truck, so it is logged as left. At 12:01 it comes back. The tracker "
             "matches it again, this is visit number two, and the rule engine raises a medium alert: Blue Ford F150 entered 2 times today.",
             lps=9, highlight=r"F150|entered"),
        Term("1.7", "Afternoon: smoke hazard", "python -m drone_agent run --show-frames  (continued)", run_window(run, "16:30:00", "16:35:20"),
             "At 16:34 the drone sees grey smoke near the shed in the backyard. This is a critical alert with an emergency recommendation.",
             lps=8, highlight=r"[Ss]moke"),
        Term("1.8", "Midnight: loitering across patrols", "python -m drone_agent run --show-frames  (continued)", run_window(run, "23:31:00", "00:01:30"),
             "Now the most interesting one. At 23:31 a person in a dark hoodie is spotted at the main gate. The next patrol, at 00:01, sees the same "
             "person again at the same place. Dwell time is thirty minutes, so: critical, person in dark hoodie loitering at main gate, 00:01, "
             "with the recommendation to dispatch the guard and switch on floodlights.", lps=8, highlight=r"hoodie"),
        Term("1.9", "Night: fence climber and unknown car", "python -m drone_agent run --show-frames  (continued)", run_window(run, "02:35:00", "03:31:30"),
             "At 2:35 someone in a black jacket is climbing the north fence, critical, and at 3:31 an unidentified black car with lights off is at "
             "the main gate, high.", lps=10, highlight=r"jacket|Black car"),
        Term("1.10", "Result: exactly 10 alerts, zero false alarms", "python -m drone_agent query --alerts --min-severity low", raw("v3_alerts"),
             "At the end of the day, these are all the alerts. Equally important is what is not alerted. The gardener, the courier, the visitor, the "
             "dog, the night guard and the owner's own car are logged, but there is no alert for them. This is exactly what keeps false alarms low.",
             lps=8),
    ])

    gal = gemini_gallery()
    V[2] = ("Video 2 · Real video with a VLM", [
        Title("2.1", "Introduction", "Real video with a VLM", "Video 2 — Gemini vision model, and CLIP vs BLIP vs YOLO",
              "In this video I show the real footage part, with a vision language model, and I compare it with CLIP, BLIP and YOLO."),
        Bullets("2.2", "How the VLM is used", "Gemini VLM — how I use it", [
            "Free: Gemini 3.5 Flash-Lite (Google AI Studio) | The older free model was retired during the project; a probe script picks a model that responds.",
            "Telemetry-aware prompt | The prompt includes the time, zone, altitude and RGB/IR camera mode, so the output reads like a security log.",
            "Structured output (Pydantic schema) | category, label, colour, make, model, plate, clothing, action, state. It goes straight into the same tracker and rules.",
            "Cached by image hash + rate-limited | Free quota is about 8 requests/min, and re-runs cost zero API calls.",
        ], "I used free drone clips from Pexels: a house with cars, a busy car park and a car park at night. For the vision model I used Google "
           "Gemini Flash Lite on the free tier. Two things are important here. One, the prompt is telemetry aware: I tell the model the time, the "
           "zone, the altitude and whether the camera is RGB or infrared. Two, I don't ask for free text. I ask for structured output, a schema with "
           "category, colour, make, plate and action. So the output goes straight into the same tracker and rules as the simulated frames. "
           "Every response is cached, because the free tier allows only a few requests per minute."),
        Gallery("2.3", "Gemini descriptions of real frames", gal,
                "These are real frames with the Gemini output. For the house, it describes the property and the parked vehicles, and it even "
                "identified a grey Land Rover Defender. For the busy car park, it says crowded parking lot with a few people walking. And at night "
                "it still describes the cars, vans, motorcycles and the people standing near them.", min_dur=22),
        Term("2.4", "Night clip through the full pipeline", "python -m drone_agent video data/sample_video/carpark_night.mp4 --perceiver gemini --start 23:59",
             raw("v2_night"),
             "Here the night clip goes through the complete pipeline. Because it is mapped to the main gate at midnight, the night rules apply and "
             "unknown vehicles are flagged. Honestly, in a public car park every car is unknown, so it raises many alerts. The right product "
             "behaviour is to aggregate them, like nine unidentified vehicles at the main gate. I have written this in the report as a next step.",
             lps=7),
        Table("2.5", "Gemini vs BLIP vs YOLO vs CLIP on the same frames", "Same frames, four free models",
              ["Frame", "Gemini (structured)", "BLIP caption", "YOLOv8n", "CLIP zero-shot"],
              [[r["image"].replace(".jpg", ""), r["gemini_caption"][:150] + f"  ({r['gemini_objects']} object types)",
                r["blip_caption"][:60], f"{r['yolo'][:50]}", r["clip_zero_shot"]] for r in comp[::2][:5]],
              [300, 640, 330, 300, 230],
              "The brief asks why CLIP versus BLIP, so I compared them on the same frames. YOLO, trained on COCO, finds almost nothing in the "
              "top-down car park, zero cars at the default size, because from forty metres a car is only a few pixels. BLIP gives a fluent but "
              "generic sentence, like a parking lot. Gemini gives the scene, the colours, the types and even the make. CLIP I don't use for captions. "
              "I use it for search, because text and images share one vector space, and its zero shot scene label was correct for all nine frames. "
              "So: the VLM for understanding, CLIP for retrieval, and local YOLO as a free offline fallback.", min_dur=30, font=20),
        Clip("2.6", "Dashboard: frames with VLM descriptions", DASH / "video.webm", -16,
             "In the dashboard, the video tab shows every analysed frame with its Gemini description and the objects that were detected. "
             "In production I would only send key frames to the VLM, to save cost and protect privacy, and run detection and tracking on the edge."),
    ])

    V[3] = ("Video 3 · Frame index, agent, context", [
        Title("3.1", "Introduction", "Frame index & Security Agent", "Video 3 — Search, follow-up questions, summary and context management",
              "In this video: the frame by frame index, the agent with follow up questions, and how I manage context for long videos."),
        Term("3.2", "Show all truck events", "python -m drone_agent query --object truck", raw("v3_truck"),
             "Every frame is stored in a SQLite database with its timestamp, zone, GPS, altitude, battery, caption and all the detections, plus a "
             "full text index and an embedding vector. So, show all truck events: every sighting of the blue F150 with frame id, zone and visit number."),
        Term("3.3", "Query by time range (across midnight)", "python -m drone_agent query --object person --start 23:00 --end 03:00", raw("v3_person"),
             "By time range: persons between eleven pm and three am. This works across midnight, because times are resolved inside the patrol day."),
        Term("3.4", "Semantic search (CLIP embeddings)", "python -m drone_agent query --semantic \"someone hanging around the entrance at night\"",
             raw("v3_semantic"),
             "And semantic search. I typed someone hanging around the entrance at night. None of these words are in the captions, but it still "
             "finds the hoodie person at the gate. This is hybrid search, keyword BM25 and CLIP vectors, combined with reciprocal rank fusion."),
        Term("3.5", "Agent: question + follow-up", "python -m drone_agent ask", chat_lines(qas[:2]),
             "This is the LangChain agent with Gemini. It has eight tools over the index. The grey line shows the tools it called. It answers with "
             "times and frame numbers, so everything can be verified. And the second question is a follow up, was its number plate ever captured, "
             "which works because the agent keeps a short conversation memory.", lps=5),
        Term("3.6", "Agent: night incidents + priority", "python -m drone_agent ask  (continued)", chat_lines(qas[2:4]),
             "Here I ask what happened between eleven pm and three am, and then which incident is most urgent. It correctly says the fence climber, "
             "because that person actually breached the boundary, and it tells the guard what to do first.", lps=5, min_dur=24),
        Picture("3.7", "Context management: hierarchical memory", ROOT / "docs/img/memory.png",
                "Now, context management. A full day is about a thousand frames, and in real life this runs every day. I cannot put all of that in the "
                "prompt. So each patrol becomes one line, older patrols are compressed into six hour blocks, and critical alerts always stay on top. "
                "With ten thousand frames the briefing stays under four thousand characters, and the agent uses tools for the exact details.",
                heading="Context stays bounded, however long the footage"),
        Term("3.8", "Bonus: one-sentence summary + recommendations", "python -m drone_agent summary", raw("v3_summary"),
             "And the bonus features: a one sentence summary of the whole day, and recommendations. Some are immediate, tagged NOW, like the smoke and "
             "the fence climber. Some are patterns, like adding hover checks at the main gate at night, and automating gate closing at nine pm, because "
             "the gate was left open on the same night strangers came near it.", lps=4),
    ])

    tests = [l for l in raw("v4_pytest") if "PASSED" in l or "passed" in l or "FAILED" in l]
    tests = [re.sub(r"\s+\[\s*\d+%\]$", "", l.replace("tests/", "")) for l in tests]
    V[4] = ("Video 4 · Testing and scalability", [
        Title("4.1", "Introduction", "Testing & scalability", "Video 4 — 42 tests and a 10,000-frame benchmark",
              "In this video I show how I validated the system: the tests, and a scalability benchmark."),
        Term("4.2", "42 tests (unit + end-to-end)", "pytest -v", tests,
             "I wrote forty two tests. The most important one is end to end: the full day must produce exactly the ten expected alerts, not one more "
             "and not one less. So if any change creates a false alarm, the test fails. There are also unit tests for tricky cases: pacing near the "
             "gate should not become a gate object, a midnight time window must wrap correctly, a known guard at night is not an intruder, and a truck "
             "with a hidden plate must still match the same truck.", lps=6, highlight=r"exact_expected|loitering|midnight|known_guard"),
        Bullets("4.3", "Validation numbers", "What the tests prove", [
            "Parser vs ground truth | precision 1.00, recall 0.96 over ~1,000 frames (5% detections dropped on purpose, 45% plates unreadable)",
            "Exact alert set | 10 expected (rule, time) pairs, 0 false positives for gardener / courier / visitor / dog / guard / owner's car",
            "Emergency paths | smoke, fence climbing, loitering: critical, one alert each, kept at the top of the agent's memory",
            "Degraded mode | no API key or a quota error -> the offline agent answers with the same tools",
        ], "I also measured the text parser against the simulator's ground truth: precision is one point zero and recall is zero point nine six. "
           "The small miss is because the simulator drops five percent of detections on purpose, like a real model. Emergency cases like smoke and "
           "fence climbing are tested, and the system also works without an API key."),
        Term("4.4", "Scalability: 10,000 frames", "python scripts/benchmark.py --days 5",
             re.sub(r"\[\s*([\d.]+),\s*([\d.]+)\s*\]", r"[\1, \2]",
                    re.sub(r"\{\s*\"frames\"[^}]*\}", lambda m: " ".join(m.group(0).split()), "\n".join(raw("v4_bench")))).splitlines(),
             f"This is the scalability test: five days, a patrol every fifteen minutes, with random background traffic, so about ten thousand frames. "
             f"The pipeline runs at about {int(bench['throughput_fps'] // 100 * 100)} frames per second on my laptop CPU, queries take a few "
             f"milliseconds, and the database is only about {int(bench['db_mb'])} megabytes, so it can run on the dock's edge computer. The real "
             f"bottleneck is the cloud VLM, which is why caching and key frame selection matter.", lps=10),
    ])

    V[5] = ("Video 5 · Dashboard and innovative features", [
        Title("5.1", "Introduction", "Dashboard & innovations", "Video 5 — live replay, objects timeline, plain-English rules",
              "In the last video I show the dashboard and the features I think are most innovative."),
        Clip("5.2", "Live patrol replay through the full pipeline", DASH / "live.webm", 4.0,
             "In the live patrol view, frames stream through the same pipeline in real time. You can see the drone's path on the property map, the "
             "current frame with telemetry, the event log and the alerts. I started at eleven pm, so in a few seconds the loitering alert at 00:01 "
             "appears, and later the fence climbing at 2:35. Everything you see is computed live, not pre-recorded.", min_dur=40, speed=1.6),
        Clip("5.3", "Objects re-identified across patrols", DASH / "objects.webm", -15,
             "Here are all the objects the tracker identified, and this timeline shows each visit. You can clearly see the blue F150 with two separate "
             "visits, which is the entered twice requirement. The owner's Innova is one object across the whole day."),
        Clip("5.4", "Alerts timeline", DASH / "alerts.webm", -15,
             "The alerts page shows every alert on a timeline by zone, with the rule that fired, the frame as evidence, and the recommendation."),
        Clip("5.5", "Plain-English rule + backtest", DASH / "rules.webm", -40, speed=1.3, say=
             "This is the feature I am most happy about. A property owner should not edit YAML. They just type the rule in English. Gemini converts "
             "it into a rule, which is validated with a Pydantic schema, so it cannot inject random logic. Before enabling it, we backtest it on "
             "today's footage, and it says this rule would have fired one time, at 2:35. So the owner sees whether a rule is too noisy before it goes live.",
             min_dur=26),
        Clip("5.6", "Agent in the dashboard", DASH / "agent.webm", -35,
             "The agent is in the dashboard too. I asked which incident last night was the most urgent. Gemini called the list alerts tool and "
             "answered: the fence climbing at the north perimeter at 2:35, frame 877, with three clear steps for the guard. Then the one sentence "
             "summary of the whole day appears at the top.", min_dur=30),
        Bullets("5.7", "Summary and next steps", "Summary", [
            "Built | telemetry-aware perception · coverage-aware tracking · YAML + plain-English rules with backtest · searchable frame index · agent with bounded memory",
            "All free, works offline | Gemini free tier, local CLIP / BLIP / YOLO; 42 tests; 10k frames benchmarked",
            "Next with more time | aerial-trained detector (VisDrone), appearance re-ID, real MAVLink telemetry, closed-loop drone actions, alert aggregation",
            "AI tools | Claude Code as pair programmer: questioned the brief, drafted code + tests, debugged model retirement and memory bug",
        ], "To summarise: telemetry aware perception, coverage aware tracking for a moving drone, rules in plain English with backtesting, a "
           "searchable frame index, and an agent with bounded memory. Everything uses free tools and also works offline. With more time I would train "
           "a detector on aerial data like VisDrone, add appearance based re-identification, connect real MAVLink telemetry, and close the loop so "
           "the drone hovers over a zone when there is an alert. I used Claude Code as my pair programmer: it helped me question the brief, draft "
           "the code and the tests, and debug real issues, like the Gemini model being retired during the project. Thank you for watching.",
           min_dur=30),
    ])
    return V


# =============================================================== render
def render(num, vt, segs):
    out = OUT / f"video{num}.mp4"
    writer = imageio_ffmpeg.write_frames(str(out), (W, H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1,
                                         output_params=["-preset", "veryfast", "-crf", "24", "-movflags", "+faststart"])
    writer.send(None)
    t = 0.0
    timeline = []
    last_bytes, last_img = None, None
    for s in segs:
        n0 = t
        cnt = 0
        for img in s.frames(vt):
            if img is not last_img:
                last_bytes, last_img = np.asarray(img, dtype=np.uint8).tobytes(), img
            writer.send(last_bytes)
            cnt += 1
        t += cnt / FPS
        timeline.append((s, n0, t))
    writer.close()
    print(f"video{num}.mp4  {t / 60:.1f} min")
    return timeline


def mmss(x):
    return f"{int(x // 60)}:{int(x % 60):02d}"


def main(which):
    V = videos()
    md = ["# Timed voiceover script", "",
          "Each video shows a blue badge (e.g. **1.5**) in the bottom-left corner. When that badge appears, read the matching part below.",
          "The timings leave enough room to speak calmly. If you finish early, just pause; if you are slower, that is fine too.", ""]
    starts = {}
    for num in which:
        vt, segs = V[num]
        tl = render(num, vt, segs)
        starts.update({s.sid: a for s, a, b in tl})
        md += [f"## Video {num} — {vt.split('· ', 1)[-1]}  (videos/video{num}.mp4, {mmss(tl[-1][2])})", ""]
        for s, a, b in tl:
            md += [f"**[{s.sid}] {mmss(a)} – {mmss(b)} · {s.title}**", "", s.say, ""]
    if DUR_OVERRIDE:                                   # voice-fitted render: keep the hand-edited script, save start times
        f = _DUR.parent / "starts.json"
        prev = json.loads(f.read_text()) if f.exists() else {}
        f.write_text(json.dumps({**prev, **starts}, indent=1))
        return
    if len(which) == 5:
        (ROOT / "my_notes" / "VOICEOVER_TIMED.md").write_text("\n".join(md), encoding="utf-8")
        print("wrote my_notes/VOICEOVER_TIMED.md")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [1, 2, 3, 4, 5])
