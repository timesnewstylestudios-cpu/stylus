"""Append-only observation log and a small JPEG beside each record.

The JPEG is a viewing copy, capped in width. The hash is of the pixels of a
fixed-width thumbnail, so two identical screens hash the same way even when
the JPEG encoder would not.
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from stylus.config import Config
from stylus.perception.types import Observation, OCRResult, UIElement
from stylus.session import utc_now


class ObservationStore:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.path = config.data_dir / "observations.jsonl"
        self.frame_dir = config.data_dir / "frames"
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def add(
        self,
        image: Image.Image,
        ocr: OCRResult,
        elements: list[UIElement],
        self_output: bool = False,
    ) -> Observation:
        image = image.convert("RGB")
        from stylus.native import image_stats

        mean_luma, _std, edge_energy = image_stats(np.asarray(image.convert("L")))
        obs_id = uuid.uuid4().hex
        frame_path = self.frame_dir / f"{obs_id}.jpg"
        _save_jpeg(image, frame_path)
        observation = Observation(
            id=obs_id,
            created=utc_now(),
            width=image.width,
            height=image.height,
            frame_sha256=frame_fingerprint(image),
            frame_path=str(frame_path),
            ocr_text=ocr.text,
            ocr_available=ocr.available,
            ocr_engine=ocr.engine,
            ocr_note=ocr.note,
            elements=[item.to_dict() for item in elements],
            self_output=self_output,
            mean_luma=mean_luma,
            edge_energy=edge_energy,
        )
        line = json.dumps(observation.to_dict(), ensure_ascii=False)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return observation

    def latest(self, limit: int = 20) -> list[Observation]:
        rows = self._read()
        return [_from_row(row) for row in rows[-limit:]]

    def _read(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows


def frame_fingerprint(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    width = 160
    height = max(1, round(rgb.height * width / max(rgb.width, 1)))
    small = rgb.resize((width, height), Image.Resampling.BILINEAR)
    return hashlib.sha256(small.tobytes()).hexdigest()


def _save_jpeg(image: Image.Image, path: Path, max_width: int = 640, quality: int = 60) -> None:
    rgb = image.convert("RGB")
    if rgb.width > max_width:
        height = max(1, round(rgb.height * max_width / rgb.width))
        rgb = rgb.resize((max_width, height), Image.Resampling.BILINEAR)
    rgb.save(path, "JPEG", quality=quality, optimize=True)


def _from_row(row: dict) -> Observation:
    return Observation(
        id=str(row["id"]),
        created=str(row["created"]),
        width=int(row["width"]),
        height=int(row["height"]),
        frame_sha256=str(row["frame_sha256"]),
        frame_path=row.get("frame_path"),
        ocr_text=str(row.get("ocr_text", "")),
        ocr_available=bool(row.get("ocr_available", False)),
        ocr_engine=str(row.get("ocr_engine", "")),
        ocr_note=str(row.get("ocr_note", "")),
        elements=list(row.get("elements", [])),
        self_output=bool(row.get("self_output", False)),
        mean_luma=float(row.get("mean_luma", 0.0)),
        edge_energy=float(row.get("edge_energy", 0.0)),
    )
