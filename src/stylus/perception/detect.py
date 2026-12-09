"""UI element detection.

The detector that always runs is geometric: it looks for rectangular regions
and labels them window, button, icon, or text field from their shape. It
does not pretend to recognize a COCO object class. A COCO YOLO model is a
poor fit here, because those class lists do not contain buttons or text
fields.

An optional ONNX model can add boxes when it follows the contract below.
That model is not downloaded or committed. ``scripts/download_weights.py``
fetches open-licensed Tesseract data; point ``STYLUS_ONNX_DETECTOR`` at an
ONNX file you trust.

ONNX contract
-------------
* input: float32 NCHW named ``image`` (dynamic height and width are fine)
* output: float32 ``[N, 6]`` or ``[1, N, 6]`` named ``boxes``
  columns are ``x, y, w, h, confidence, class_id`` in the network's input
  pixel space
* class ids: 0 window, 1 button, 2 icon, 3 text field
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from stylus.perception.ocr import prepare_image
from stylus.perception.types import UIElement

_CLASS_BY_ID = {0: "window", 1: "button", 2: "icon", 3: "text_field"}
_MAX_ELEMENTS = 80


def detect_ui(image: Image.Image, onnx_path: Path | None = None) -> list[UIElement]:
    """Detect UI rectangles, then optional ONNX boxes, in original pixel space."""

    # One thread. The target CPU has two cores and is also running a desktop.
    cv2.setNumThreads(1)
    found = _geometry(image)
    if onnx_path is not None:
        found.extend(detect_onnx(image, onnx_path))
    return _nms(found)[:_MAX_ELEMENTS]


def _geometry(image: Image.Image) -> list[UIElement]:
    prepared, scale = prepare_image(image, max_side=1280)
    gray = cv2.cvtColor(np.asarray(prepared), cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
    _, binary = cv2.threshold(gradient, 18, 255, cv2.THRESH_BINARY)
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
    )
    contours, _hierarchy = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    inv = 1.0 / scale
    found: list[UIElement] = []
    image_w, image_h = image.size
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        if perimeter < 20:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 8 or h < 8:
            continue
        area = float(cv2.contourArea(contour))
        fill = area / float(w * h)
        # A wide text field is only a few pixels tall, so polygon approximation
        # collapses its short sides. Fill plus an axis-aligned min-area rect
        # is the rectangle test instead.
        if fill < 0.7 or not _axis_aligned(contour, w, h):
            continue
        ox = int(round(x * inv))
        oy = int(round(y * inv))
        ow = max(1, int(round(w * inv)))
        oh = max(1, int(round(h * inv)))
        kind = _classify(ow, oh, image_w, image_h)
        if kind is None:
            continue
        confidence = max(0.35, min(0.95, 0.45 + 0.5 * fill))
        found.append(
            UIElement(
                kind=kind,
                x=ox,
                y=oy,
                w=ow,
                h=oh,
                confidence=round(confidence, 3),
                source="geometry",
            )
        )
    return found


def _axis_aligned(contour, w: int, h: int) -> bool:
    (_center, (rw, rh), _angle) = cv2.minAreaRect(contour)
    if rw < 1 or rh < 1:
        return False
    longer_ok = abs(max(rw, rh) / max(w, h) - 1.0) < 0.2
    shorter_ok = abs(min(rw, rh) / min(w, h) - 1.0) < 0.25
    return longer_ok and shorter_ok


def _classify(w: int, h: int, image_w: int, image_h: int) -> str | None:
    if w < 12 or h < 12 or image_w <= 0 or image_h <= 0:
        return None
    fw = w / image_w
    fh = h / image_h
    if fw > 0.98 and fh > 0.98:
        return None
    aspect = w / h
    if fw >= 0.35 and fh >= 0.28:
        return "window"
    if 0.80 <= aspect <= 1.25 and 16 <= min(w, h) and max(w, h) <= 96:
        return "icon"
    if aspect >= 5.0 and 14 <= h <= 46 and w >= 80:
        return "text_field"
    if 1.4 <= aspect <= 4.5 and 20 <= h <= 68 and 40 <= w <= 260:
        return "button"
    return None


def detect_onnx(image: Image.Image, model_path: Path) -> list[UIElement]:
    """Run a contract-compliant ONNX detector. CPU execution provider only."""

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is not installed; the geometry detector still runs without it"
        ) from exc
    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    input_meta = session.get_inputs()[0]
    in_h, in_w = _hw(input_meta.shape)
    resized = image.convert("RGB").resize((in_w, in_h), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    blob = np.transpose(array, (2, 0, 1))[None, ...]
    outputs = session.run(None, {input_meta.name: blob})
    boxes = _boxes_from_outputs(session.get_outputs(), outputs)
    if boxes.size == 0:
        return []
    sx = image.width / in_w
    sy = image.height / in_h
    found: list[UIElement] = []
    for row in boxes:
        x, y, w, h, conf, class_id = (float(v) for v in row[:6])
        if conf < 0.3 or w <= 1 or h <= 1:
            continue
        kind = _CLASS_BY_ID.get(int(round(class_id)))
        if kind is None:
            continue
        found.append(
            UIElement(
                kind=kind,
                x=int(round(x * sx)),
                y=int(round(y * sy)),
                w=max(1, int(round(w * sx))),
                h=max(1, int(round(h * sy))),
                confidence=round(max(0.0, min(conf, 1.0)), 3),
                source="onnx",
            )
        )
    return found


def _hw(shape: list) -> tuple[int, int]:
    def dim(value: object, fallback: int) -> int:
        if isinstance(value, int) and value > 0:
            return value
        return fallback

    if len(shape) >= 4:
        return dim(shape[-2], 32), dim(shape[-1], 32)
    return 32, 32


def _boxes_from_outputs(metas: list, outputs: list) -> np.ndarray:
    chosen = None
    for meta, value in zip(metas, outputs, strict=False):
        if meta.name == "boxes":
            chosen = value
            break
    if chosen is None and outputs:
        chosen = outputs[0]
    if chosen is None:
        return np.zeros((0, 6), dtype=np.float32)
    array = np.asarray(chosen, dtype=np.float32)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2 or array.shape[1] < 6:
        raise ValueError(
            "ONNX detector output must be float32 [N, 6] (x, y, w, h, confidence, class_id)"
        )
    return array


def _nms(elements: list[UIElement], iou_limit: float = 0.5) -> list[UIElement]:
    ordered = sorted(elements, key=lambda item: item.confidence, reverse=True)
    kept: list[UIElement] = []
    for candidate in ordered:
        if all(_iou(candidate, other) < iou_limit or candidate.kind != other.kind for other in kept):
            kept.append(candidate)
    return kept


def _iou(a: UIElement, b: UIElement) -> float:
    ax2, ay2 = a.x + a.w, a.y + a.h
    bx2, by2 = b.x + b.w, b.y + b.h
    ix1, iy1 = max(a.x, b.x), max(a.y, b.y)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = a.w * a.h + b.w * b.h - inter
    if union <= 0:
        return 0.0
    return inter / union
