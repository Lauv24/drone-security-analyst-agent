"""Render architecture diagrams to PNG (docs/img/) with Pillow - no external tools needed."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)


def font(size, bold=False):
    for name in (("arialbd.ttf" if bold else "arial.ttf"), "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


COL = {"in": "#dbeafe", "perc": "#fef3c7", "core": "#dcfce7", "store": "#ede9fe", "ai": "#fee2e2", "out": "#e0f2fe"}
EDGE = "#334155"


def box(d, xy, text, fill, f, sub=None, fs=None):
    x0, y0, x1, y1 = xy
    d.rounded_rectangle(xy, radius=14, fill=fill, outline=EDGE, width=2)
    lines = text.split("\n")
    total = len(lines) * (f.size + 4) + ((fs.size + 4) * len(sub.split("\n")) if sub else 0)
    y = (y0 + y1) / 2 - total / 2
    for ln in lines:
        w = d.textlength(ln, font=f)
        d.text(((x0 + x1) / 2 - w / 2, y), ln, fill="#0f172a", font=f)
        y += f.size + 4
    if sub:
        for ln in sub.split("\n"):
            w = d.textlength(ln, font=fs)
            d.text(((x0 + x1) / 2 - w / 2, y), ln, fill="#475569", font=fs)
            y += fs.size + 4


def arrow(d, a, b, label=None, f=None):
    d.line([a, b], fill=EDGE, width=3)
    import math
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    L = 14
    p1 = (b[0] - L * math.cos(ang - 0.4), b[1] - L * math.sin(ang - 0.4))
    p2 = (b[0] - L * math.cos(ang + 0.4), b[1] - L * math.sin(ang + 0.4))
    d.polygon([b, p1, p2], fill=EDGE)
    if label and f:
        d.text(((a[0] + b[0]) / 2 + 6, (a[1] + b[1]) / 2 - 18), label, fill="#475569", font=f)


def architecture():
    W, H = 1800, 1050
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    F, FS, FT = font(24, True), font(18), font(34, True)
    d.text((40, 25), "Drone Security Analyst Agent - architecture", fill="#0f172a", font=FT)
    # inputs
    box(d, (40, 120, 330, 230), "Telemetry", COL["in"], F, "GPS, altitude, battery,\nmission, camera", FS)
    box(d, (40, 300, 330, 410), "Video frames", COL["in"], F, "simulated text  |  mp4", FS)
    box(d, (420, 120, 720, 230), "Zone resolver", COL["core"], F, "GPS -> property zone\ngeofence check", FS)
    # perceivers
    box(d, (420, 290, 720, 360), "Text parser", COL["perc"], F, None)
    box(d, (420, 375, 720, 465), "Gemini VLM", COL["ai"], F, "telemetry-aware prompt\nstructured JSON, cached", FS)
    box(d, (420, 480, 720, 550), "YOLOv8n + BLIP (CPU)", COL["perc"], F, None)
    box(d, (800, 330, 1060, 470), "Detections", COL["core"], F, "one schema for\nall perceivers", FS)
    box(d, (1140, 120, 1440, 250), "Tracker", COL["core"], F, "re-ID, visits, dwell,\ncoverage-aware departure", FS)
    box(d, (1140, 330, 1440, 470), "Rule engine", COL["core"], F, "YAML security + safety\nNL rules + backtest", FS)
    box(d, (1500, 120, 1770, 250), "Event log", COL["out"], F, "spotted / moved / left", FS)
    box(d, (1500, 330, 1770, 470), "Alerts", COL["ai"], F, "severity, dedup,\nrecommendation", FS)
    box(d, (800, 620, 1240, 790), "Frame index (SQLite)", COL["store"], F,
        "frames | detections | tracks | events | alerts\nFTS5 keyword + CLIP/hash vectors\nstructured / keyword / semantic / hybrid", FS)
    box(d, (1320, 620, 1770, 790), "Hierarchical memory", COL["store"], F,
        "patrol line -> 6h block -> day\nbriefing within char budget\ncritical alerts first", FS)
    box(d, (800, 870, 1770, 1010), "LangChain agent (Gemini)  -  8 tools over the index", COL["ai"], F,
        "search_frames  find_objects  list_alerts  object_history  zone_activity  timeline  objects_overview  drone_status\n"
        "-> answers with frame ids, one-sentence summary, recommendations  |  offline intent router fallback", FS)
    box(d, (40, 870, 700, 1010), "CLI  +  Streamlit dashboard", COL["out"], F,
        "live patrol map, index search, alerts, objects timeline,\nagent chat, rule builder, VLM frame gallery", FS)
    # arrows
    arrow(d, (330, 175), (420, 175))
    arrow(d, (330, 355), (420, 325)); arrow(d, (330, 355), (420, 420)); arrow(d, (330, 355), (420, 515))
    arrow(d, (570, 230), (570, 290), "zone, time", FS)
    arrow(d, (720, 325), (800, 380)); arrow(d, (720, 420), (800, 400)); arrow(d, (720, 515), (800, 440))
    arrow(d, (1060, 380), (1140, 200)); arrow(d, (1290, 250), (1290, 330))
    arrow(d, (720, 175), (1140, 175))
    arrow(d, (1440, 185), (1500, 185)); arrow(d, (1440, 400), (1500, 400))
    arrow(d, (930, 470), (930, 620)); arrow(d, (1600, 470), (1600, 620)); arrow(d, (1630, 250), (1700, 330))
    arrow(d, (1020, 790), (1020, 870)); arrow(d, (1540, 790), (1540, 870))
    arrow(d, (800, 940), (700, 940))
    img.save(OUT / "architecture.png")


def memory():
    W, H = 1600, 420
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    F, FS, FT = font(22, True), font(17), font(28, True)
    d.text((30, 20), "Context management - hierarchical memory keeps the agent prompt bounded", fill="#0f172a", font=FT)
    box(d, (30, 110, 300, 250), "~1,000 frames / day", COL["in"], F, "~21 per patrol", FS)
    box(d, (380, 110, 680, 250), "Patrol summary", COL["core"], F, "1 line per mission", FS)
    box(d, (760, 60, 1060, 180), "Last 6 patrols", COL["core"], F, "kept verbatim", FS)
    box(d, (760, 200, 1060, 320), "6-hour blocks", COL["store"], F, "older patrols rolled up", FS)
    box(d, (760, 330, 1060, 405), "Critical/high alerts", COL["ai"], F, None)
    box(d, (1140, 110, 1570, 300), "Agent briefing", COL["ai"], F, "<= 4,000 chars\n10k frames -> 3,995 chars\n+ tools for exact facts", FS)
    arrow(d, (300, 180), (380, 180)); arrow(d, (680, 160), (760, 120)); arrow(d, (680, 210), (760, 260))
    arrow(d, (1060, 120), (1140, 170)); arrow(d, (1060, 260), (1140, 220)); arrow(d, (1060, 367), (1140, 280))
    img.save(OUT / "memory.png")


if __name__ == "__main__":
    architecture()
    memory()
    print("wrote", list(OUT.glob("*.png")))
