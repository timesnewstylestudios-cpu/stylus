"""Records shared by capture, OCR, detection, and the observation log."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class CapturedFrame:
    image: Any
    monitor: dict[str, int]


@dataclass
class OCRWord:
    text: str
    confidence: float
    x: int
    y: int
    w: int
    h: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class OCRResult:
    text: str
    words: list[OCRWord]
    available: bool
    engine: str
    note: str


@dataclass
class UIElement:
    kind: str
    x: int
    y: int
    w: int
    h: int
    confidence: float
    source: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class Observation:
    id: str
    created: str
    width: int
    height: int
    frame_sha256: str
    frame_path: str | None
    ocr_text: str
    ocr_available: bool
    ocr_engine: str
    ocr_note: str
    elements: list[dict[str, object]] = field(default_factory=list)
    self_output: bool = False
    mean_luma: float = 0.0
    edge_energy: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
