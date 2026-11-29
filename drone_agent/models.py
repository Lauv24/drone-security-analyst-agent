"""Core data models shared by every stage of the pipeline."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

Category = Literal["person", "vehicle", "animal", "hazard", "structure", "other"]
Severity = Literal["info", "low", "medium", "high", "critical"]
SEVERITY_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}

# Vehicle words normalised to a canonical type so "pickup", "pickup truck" and "truck" match.
VEHICLE_CANON = {
    "pickup": "truck", "pickup truck": "truck", "truck": "truck", "lorry": "truck",
    "car": "car", "sedan": "car", "hatchback": "car", "suv": "suv", "jeep": "suv",
    "van": "van", "minivan": "van", "bus": "bus",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "scooter": "motorcycle", "bike": "motorcycle",
    "bicycle": "bicycle", "cycle": "bicycle",
}


class Telemetry(BaseModel):
    timestamp: datetime
    lat: float
    lon: float
    x_m: float
    y_m: float
    altitude_m: float
    heading_deg: float = 0.0
    speed_mps: float = 0.0
    battery_pct: float = 100.0
    mission_id: str = "M0"
    waypoint: Optional[str] = None
    camera: Literal["rgb", "ir"] = "rgb"


class Frame(BaseModel):
    frame_id: int
    timestamp: datetime
    description: str = ""                 # simulated text, or VLM caption
    image_path: Optional[str] = None
    source: Literal["simulated", "video"] = "simulated"
    telemetry: Telemetry
    truth: Optional[list[dict]] = None    # ground-truth objects (simulation only, never used by pipeline)


class Detection(BaseModel):
    category: Category
    label: str                            # truck, person, smoke, gate, dog ...
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    plate: Optional[str] = None
    attributes: list[str] = Field(default_factory=list)   # clothing / carried items
    action: Optional[str] = None
    state: Optional[str] = None
    confidence: float = 0.9

    def canonical_label(self) -> str:
        if self.category == "vehicle":
            return VEHICLE_CANON.get(self.label.lower(), self.label.lower())
        return self.label.lower()

    def display_name(self) -> str:
        """Human readable name, e.g. 'Blue Ford F150' or 'Person in dark hoodie'."""
        if self.category == "vehicle":
            parts = [self.color, self.make, self.model]
            name = " ".join(p for p in parts if p)
            if not (self.make or self.model):
                name = f"{name} {self.label}".strip()
            name = name[:1].upper() + name[1:]
            return name or "Vehicle"
        if self.category == "person":
            clothing = [a for a in self.attributes if not a.startswith("carrying")]
            return f"Person in {clothing[0]}" if clothing else "Person"
        if self.category == "structure" and self.state:
            return f"{self.label} ({self.state})"
        name = f"{self.color} {self.label}" if self.color and self.category == "animal" else self.label
        return name[:1].upper() + name[1:]


class Observation(BaseModel):
    """A detection placed in time & space and associated to a tracked object."""
    frame_id: int
    timestamp: datetime
    zone: str
    zone_name: str
    detection: Detection
    track_id: str
    name: str
    visit_no: int = 1
    is_new_visit: bool = False
    zone_changed: bool = False
    dwell_s: float = 0.0                  # time in current zone during this visit
    known: bool = False
    known_name: Optional[str] = None


class Event(BaseModel):
    timestamp: datetime
    frame_id: Optional[int]
    track_id: Optional[str]
    event_type: Literal["arrived", "moved", "departed", "hazard", "state", "telemetry"]
    zone: Optional[str]
    category: Optional[str]
    name: str
    message: str


class Alert(BaseModel):
    alert_id: str
    rule_id: str
    severity: Severity
    timestamp: datetime
    zone: Optional[str]
    message: str
    recommendation: str = ""
    frame_id: Optional[int] = None
    track_id: Optional[str] = None
