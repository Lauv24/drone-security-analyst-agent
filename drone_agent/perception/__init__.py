"""Perception: turn a frame (text or image) into structured detections.

All perceivers share one interface so the pipeline does not care whether the frame
came from the simulator, Gemini (VLM), or the local CPU stack (YOLO + BLIP).
"""
from __future__ import annotations

from typing import Protocol

from ..models import Detection, Frame
from .text_parser import parse_description


class Perceiver(Protocol):
    name: str

    def perceive(self, frame: Frame) -> tuple[str, list[Detection]]:
        """Return (caption, detections)."""
        ...


class TextPerceiver:
    """For simulated frames: the description *is* the caption; parse it into detections."""
    name = "text-parser"

    def perceive(self, frame: Frame) -> tuple[str, list[Detection]]:
        return frame.description, parse_description(frame.description)


def get_perceiver(kind: str = "text") -> Perceiver:
    if kind == "text":
        return TextPerceiver()
    if kind == "gemini":
        from .vlm import GeminiPerceiver
        return GeminiPerceiver()
    if kind == "local":
        from .local import LocalPerceiver
        return LocalPerceiver()
    raise ValueError(f"unknown perceiver {kind}")
