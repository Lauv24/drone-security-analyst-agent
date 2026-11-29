"""Fully local, free, CPU-only perceiver: YOLOv8n (detection) + BLIP (caption) + pixel colour.

Used as the offline baseline and for the CLIP/BLIP/Gemini comparison in the report.
YOLO gives reliable boxes/classes but no semantics (no make/model, no actions);
BLIP gives a sentence but is generic ("a car parked in a parking lot"). Gemini wins on
security-relevant detail, the local stack wins on cost/latency/privacy.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

from ..models import Detection, Frame
from .text_parser import parse_description

YOLO_MAP = {
    "person": ("person", "person"), "car": ("vehicle", "car"), "truck": ("vehicle", "truck"),
    "bus": ("vehicle", "bus"), "motorcycle": ("vehicle", "motorcycle"), "bicycle": ("vehicle", "bicycle"),
    "dog": ("animal", "dog"), "cat": ("animal", "cat"), "cow": ("animal", "cow"), "bird": ("animal", "bird"),
    "horse": ("animal", "horse"), "sheep": ("animal", "sheep"),
}
NAMED = {
    "white": (235, 235, 235), "black": (25, 25, 25), "grey": (128, 128, 128), "silver": (180, 180, 185),
    "red": (190, 30, 30), "blue": (30, 60, 180), "green": (40, 140, 60), "yellow": (220, 200, 40),
    "orange": (230, 120, 30), "brown": (120, 75, 40),
}


def dominant_color(img: Image.Image, box) -> str:
    x0, y0, x1, y1 = map(int, box)
    w, h = x1 - x0, y1 - y0
    crop = img.crop((x0 + w // 4, y0 + h // 4, x1 - w // 4, y1 - h // 4)).convert("RGB").resize((24, 24))
    px = np.asarray(crop).reshape(-1, 3).astype(float)
    med = np.median(px, axis=0)
    return min(NAMED, key=lambda n: np.linalg.norm(med - np.array(NAMED[n])))


@lru_cache(maxsize=1)
def _yolo():
    from ultralytics import YOLO
    return YOLO("yolov8n.pt")


@lru_cache(maxsize=1)
def _blip():
    from transformers import BlipForConditionalGeneration, BlipProcessor
    name = "Salesforce/blip-image-captioning-base"
    return BlipProcessor.from_pretrained(name), BlipForConditionalGeneration.from_pretrained(name)


class LocalPerceiver:
    name = "yolo+blip"

    def __init__(self, conf: float = 0.2, caption: bool = True, imgsz: int = 1280):
        # Aerial nadir views = tiny objects; COCO YOLO needs a large input size and low threshold.
        self.conf = conf
        self.caption = caption
        self.imgsz = imgsz

    def perceive(self, frame: Frame, zone_name: str = "unknown") -> tuple[str, list[Detection]]:
        img = Image.open(frame.image_path).convert("RGB")
        dets: list[Detection] = []
        res = _yolo()(img, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        for b in res.boxes:
            cls = res.names[int(b.cls)]
            if cls not in YOLO_MAP:
                continue
            cat, label = YOLO_MAP[cls]
            box = b.xyxy[0].tolist()
            color = dominant_color(img, box) if cat == "vehicle" else None
            dets.append(Detection(category=cat, label=label, color=color, confidence=round(float(b.conf), 2)))
        caption = ""
        if self.caption:
            proc, model = _blip()
            inputs = proc(img, "an aerial security camera view of", return_tensors="pt")
            out = model.generate(**inputs, max_new_tokens=30)
            caption = proc.decode(out[0], skip_special_tokens=True)
            # BLIP may mention things YOLO missed (e.g. smoke) - merge hazard words in
            for d in parse_description(caption):
                if d.category in ("hazard", "structure"):
                    dets.append(d)
        counts: dict[str, int] = {}
        for d in dets:
            counts[d.display_name()] = counts.get(d.display_name(), 0) + 1
        summary = ", ".join(f"{n} x{c}" if c > 1 else n for n, c in counts.items()) or "no objects"
        return f"{caption} | YOLO: {summary}", dets
