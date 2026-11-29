"""Rule-based parser: free-text frame description -> structured detections.

Generated with Claude Code (prompted with the assignment examples + sample simulator
output), then hardened with the unit tests in tests/test_parser.py.

Works on simulated descriptions *and* on captions from a VLM/BLIP, so every input
source ends up in the same structured form before tracking and rules.
"""
from __future__ import annotations

import re

from ..models import Detection

COLORS = ["white", "black", "blue", "red", "grey", "gray", "silver", "green", "yellow", "orange",
          "brown", "dark", "beige", "maroon", "purple", "pink", "golden"]
MAKES = ["toyota", "ford", "honda", "hyundai", "maruti", "suzuki", "tata", "mahindra", "bmw",
         "mercedes", "audi", "kia", "tesla", "chevrolet", "nissan", "volkswagen", "renault", "skoda", "mg"]
VEHICLE_NOUNS = ["pickup truck", "pickup", "truck", "lorry", "sedan", "hatchback", "suv", "jeep", "minivan",
                 "van", "bus", "motorcycle", "motorbike", "scooter", "bicycle", "car", "vehicle"]
PERSON_RE = re.compile(r"\b(person|people|man|men|woman|women|individual|figure|intruder|someone|"
                       r"pedestrian|worker|boy|girl|guard|courier)\b", re.I)
ANIMAL_RE = re.compile(r"\b(dog|cat|cow|monkey|bird|snake|goat|deer)s?\b", re.I)
HAZARD_RE = re.compile(r"\b(fire|flames|smoke)\b", re.I)
GATE_RE = re.compile(r"\bgate\b[^,;.]*?\b(open|closed|shut|ajar)\b|\b(open|closed)\s+gate\b", re.I)
PLATE_RE = re.compile(r"\b([A-Z]{2}\s?\d{1,2}\s?[A-Z]{1,3}\s?\d{3,4})\b")
CLOTHING_RE = re.compile(
    r"\b(?:in|wearing)\s+(?:an?\s+)?((?:[a-z]+\s){0,2}?(?:hoodie|jacket|uniform|shirt|t-shirt|kurta|cap|"
    r"saree|coat|raincoat|clothes|clothing|helmet|vest|dress|mask))\b", re.I)
CARRY_RE = re.compile(r"\bcarrying\s+(?:an?\s+|the\s+)?([a-z ]+?)(?=,|;|\.|$| at | near | and )", re.I)
ACTIONS = ["climbing", "tampering", "jumping", "loitering", "pacing", "running", "walking", "jogging",
           "standing", "sitting", "crouching", "entering", "leaving", "exiting", "parked", "driving",
           "delivering", "mowing", "ringing the doorbell", "talking", "rising", "burning", "spreading"]
EMPTY_RE = re.compile(r"\b(no activity|nothing (notable|moving)|area clear|no objects|no movement)\b", re.I)


def _norm_color(c: str | None) -> str | None:
    if not c:
        return None
    c = c.lower()
    return "grey" if c == "gray" else c


def _find_action(text: str) -> str | None:
    low = text.lower()
    best = None
    for a in ACTIONS:
        i = low.find(a)
        if i >= 0 and (best is None or i < best[0]):
            best = (i, a)
    if not best:
        return None
    # keep the action with its object, e.g. "climbing the fence"
    m = re.search(re.escape(best[1]) + r"(\s+(?:the|a|an)\s+[a-z]+)?", low)
    return m.group(0).strip() if m else best[1]


def _norm_model(tok: str) -> str:
    tok = tok.replace("-", "")
    return tok.upper() if any(ch.isdigit() for ch in tok) else tok.capitalize()


def _parse_vehicle(clause: str) -> Detection | None:
    low = clause.lower()
    noun, pos = None, -1
    for n in VEHICLE_NOUNS:
        m = re.search(rf"\b{n}\b", low)
        if m and (noun is None or n != "vehicle"):
            noun, pos = n, m.start()
            if n != "vehicle":
                break
    if noun is None:
        return None
    before = low[:pos].split() if pos >= 0 else []
    window = before[-5:]
    color = next((w for w in reversed(window) if w in COLORS), None)
    if color is None:                       # "Vehicle - white van" or color later in clause
        color = next((w for w in low.split() if w.strip(",:") in COLORS), None)
        color = color.strip(",:") if color else None
    make = next((mk for mk in MAKES if re.search(rf"\b{mk}\b", low)), None)
    model = None
    if make:
        mm = re.search(rf"\b{make}\s+([a-z0-9-]+)", low)
        if mm and mm.group(1) not in VEHICLE_NOUNS and mm.group(1) not in ("pickup",):
            model = _norm_model(mm.group(1))
    plate_m = PLATE_RE.search(clause.upper())
    attrs = []
    if "lights off" in low:
        attrs.append("lights off")
    label = "truck" if noun in ("pickup", "pickup truck") else noun
    if label == "vehicle":
        # generic noun - try to find a specific one elsewhere in the clause
        label = next((n for n in VEHICLE_NOUNS if n != "vehicle" and re.search(rf"\b{n}\b", low)), "vehicle")
        label = "truck" if label in ("pickup", "pickup truck") else label
    return Detection(category="vehicle", label=label, color=_norm_color(color),
                     make=make.capitalize() if make and make not in ("bmw", "mg") else (make.upper() if make else None),
                     model=model, plate=plate_m.group(1).replace(" ", "") if plate_m else None,
                     attributes=attrs, action=_find_action(clause), confidence=0.85)


def _parse_person(clause: str) -> Detection | None:
    if not PERSON_RE.search(clause):
        return None
    attrs = [m.group(1).lower().strip() for m in CLOTHING_RE.finditer(clause)]
    for m in CARRY_RE.finditer(clause):
        attrs.append("carrying " + m.group(1).lower().strip())
    return Detection(category="person", label="person", attributes=attrs,
                     action=_find_action(clause), confidence=0.85)


def _split_clauses(text: str) -> list[str]:
    text = re.sub(r"^\s*frame\s*\d+\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"\bIR thermal view\.\s*", "", text, flags=re.I)
    parts = re.split(r";|\.\s+|\.$|\band then\b", text)
    out: list[str] = []
    for p in parts:
        p = p.strip(" ,.")
        if not p:
            continue
        # split "X and Y" only if both halves mention a detectable object
        sub = re.split(r"\s+and\s+", p)
        if len(sub) > 1 and all(_has_object(s) for s in sub):
            out.extend(s.strip() for s in sub)
        else:
            out.append(p)
    return out


def _has_object(s: str) -> bool:
    low = s.lower()
    return bool(PERSON_RE.search(s) or ANIMAL_RE.search(s) or HAZARD_RE.search(s) or GATE_RE.search(s)
                or any(re.search(rf"\b{n}\b", low) for n in VEHICLE_NOUNS))


def parse_description(text: str) -> list[Detection]:
    """Turn 'Blue Ford F150 pickup parked at the garage, plate MH14CD4321' into Detections."""
    dets: list[Detection] = []
    if not text or (EMPTY_RE.search(text) and not _has_object(EMPTY_RE.sub("", text))):
        return dets
    for clause in _split_clauses(text):
        low = clause.lower()
        hz = HAZARD_RE.search(clause)
        if hz:
            color = next((c for c in COLORS if re.search(rf"\b{c}\b", low)), None)
            label = "fire" if hz.group(1).lower() == "flames" else hz.group(1).lower()
            dets.append(Detection(category="hazard", label=label, color=_norm_color(color),
                                  action=_find_action(clause), confidence=0.8))
            continue
        g = GATE_RE.search(clause)
        if g:
            state = (g.group(1) or g.group(2)).lower()
            state = "closed" if state in ("shut", "closed") else "open"
            dets.append(Detection(category="structure", label="gate", state=state, confidence=0.9))
        an = ANIMAL_RE.search(clause)
        if an and not PERSON_RE.search(clause):
            color = next((c for c in COLORS if re.search(rf"\b{c}\b", low[:an.start()])), None)
            dets.append(Detection(category="animal", label=an.group(1).lower(), color=_norm_color(color),
                                  action=_find_action(clause), confidence=0.8))
            continue
        person = _parse_person(clause)
        vehicle = _parse_vehicle(clause) if any(re.search(rf"\b{n}\b", low) for n in VEHICLE_NOUNS) else None
        if person:
            dets.append(person)
        if vehicle:
            dets.append(vehicle)
    return dets
