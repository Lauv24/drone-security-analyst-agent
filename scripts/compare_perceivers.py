"""Compare perception options on the same real frames: Gemini VLM vs BLIP vs YOLOv8n vs CLIP zero-shot.

    python scripts/compare_perceivers.py            (uses frames in data/video_index.db; Gemini results come from cache)

Writes docs/perceiver_comparison.md (+ .json) used in the report.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from drone_agent.embeddings import get_embedder  # noqa: E402
from drone_agent.index import FrameIndex  # noqa: E402
from drone_agent.models import Frame, Telemetry  # noqa: E402
from drone_agent.perception.local import LocalPerceiver  # noqa: E402

CLIP_LABELS = [
    "an aerial photo of a parking lot full of cars", "an aerial photo of a house with a car in the driveway",
    "an aerial photo of people walking", "a dark night-time aerial photo of a car park with lights",
    "an aerial photo of an empty road", "an aerial photo of smoke or fire", "an aerial photo of a person climbing a fence",
]


def main(db="data/video_index.db", per_clip=3):
    idx = FrameIndex(ROOT / db)
    frames = idx.frames_between(limit=1000)
    by_clip: dict[str, list] = {}
    for f in frames:
        by_clip.setdefault(f["mission_id"], []).append(f)
    sample = [f for fs in by_clip.values() for f in fs[:: max(1, len(fs) // per_clip)][:per_clip]]

    local = LocalPerceiver()
    clip = get_embedder("clip")
    lab_vecs = clip.embed_texts(CLIP_LABELS)
    rows = []
    for f in sample:
        fr = Frame(frame_id=f["frame_id"], timestamp=f["ts"], image_path=f["image_path"], source="video",
                   telemetry=Telemetry(timestamp=f["ts"], lat=f["lat"], lon=f["lon"], x_m=f["x"], y_m=f["y"],
                                       altitude_m=f["altitude"], camera=f["camera"]))
        dets_g = [r[0] for r in idx.db.execute("SELECT name FROM detections WHERE frame_id=?", (f["frame_id"],))]
        t0 = time.perf_counter()
        cap_l, dets_l = local.perceive(fr)
        t_local = time.perf_counter() - t0
        t0 = time.perf_counter()
        iv = clip.embed_images([f["image_path"]])[0]
        sims = lab_vecs @ iv
        t_clip = time.perf_counter() - t0
        best = int(np.argmax(sims))
        blip, yolo = (cap_l.split(" | YOLO: ") + [""])[:2]
        rows.append({
            "frame_id": f["frame_id"], "clip": f["mission_id"], "image": Path(f["image_path"]).name,
            "gemini_caption": f["caption"], "gemini_objects": len(dets_g),
            "gemini_object_names": sorted(set(dets_g))[:6],
            "blip_caption": blip, "yolo": yolo, "yolo_objects": sum(1 for d in dets_l if d.category != "hazard"),
            "clip_zero_shot": CLIP_LABELS[best].replace("an aerial photo of ", ""), "clip_score": round(float(sims[best]), 3),
            "local_s": round(t_local, 2), "clip_s": round(t_clip, 2),
        })
        print(f"{rows[-1]['image']}: gemini={len(dets_g)} yolo={rows[-1]['yolo_objects']} clip={rows[-1]['clip_zero_shot']}")

    (ROOT / "docs" / "perceiver_comparison.json").write_text(json.dumps(rows, indent=2))
    md = ["# Perceiver comparison on real Pexels frames", "",
          "| Frame | Gemini VLM (structured) | BLIP caption | YOLOv8n | CLIP zero-shot |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| `{r['image']}` | {r['gemini_caption'][:180]} (**{r['gemini_objects']} objects**: "
                  f"{', '.join(r['gemini_object_names'])}) | {r['blip_caption']} | {r['yolo']} ({r['yolo_objects']}) "
                  f"| {r['clip_zero_shot']} ({r['clip_score']}) |")
    (ROOT / "docs" / "perceiver_comparison.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote docs/perceiver_comparison.md")


if __name__ == "__main__":
    main()
