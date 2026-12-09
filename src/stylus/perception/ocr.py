"""Local OCR. Tesseract is optional at runtime.

If the binary is missing, the result says so and the text is empty. Stylus
does not invent characters it did not read. Word boxes are scaled back to
the original image when the picture was shrunk for the engine.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from stylus.perception.types import OCRResult, OCRWord

_MAX_SIDE = 1280
_MAX_WORDS = 300
_MAX_CHARS = 8000


def prepare_image(image: Image.Image, max_side: int = _MAX_SIDE) -> tuple[Image.Image, float]:
    """Return a RGB image no larger than ``max_side`` and the scale that was applied."""

    rgb = image.convert("RGB")
    longest = max(rgb.size)
    if longest <= max_side:
        return rgb, 1.0
    scale = max_side / longest
    resized = rgb.resize(
        (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))),
        Image.Resampling.BILINEAR,
    )
    return resized, scale


def find_tessdata(root: Path) -> Path | None:
    """Return a tessdata directory downloaded by ``scripts/download_weights.py``."""

    path = Path(root) / "models" / "tessdata"
    if (path / "eng.traineddata").is_file():
        return path
    return None


class TesseractOCR:
    """Read text with the local tesseract binary, if it is installed."""

    def __init__(self, tessdata_dir: Path | None = None) -> None:
        self.tessdata_dir = tessdata_dir

    def read(self, image: Image.Image) -> OCRResult:
        try:
            import pytesseract
        except ImportError:
            return _unavailable("pytesseract is not installed")
        prepared, scale = prepare_image(image)
        config = "--psm 11"
        if self.tessdata_dir is not None:
            config += f" --tessdata-dir {self.tessdata_dir}"
        try:
            data = pytesseract.image_to_data(
                prepared,
                output_type=pytesseract.Output.DICT,
                config=config,
            )
        except pytesseract.TesseractNotFoundError:
            return _unavailable("tesseract binary not found on PATH")
        except Exception as exc:  # pytesseract raises TesseractError, a RuntimeError
            return _unavailable(f"tesseract failed: {exc}")
        return _from_tesseract_dict(data, scale)


def _unavailable(note: str) -> OCRResult:
    return OCRResult(text="", words=[], available=False, engine="tesseract", note=note)


def _from_tesseract_dict(data: dict, scale: float) -> OCRResult:
    inv = 1.0 / scale if scale else 1.0
    words: list[OCRWord] = []
    lines: list[str] = []
    buffer: list[str] = []
    current: tuple[int, int] | None = None
    count = len(data.get("text", []))
    for index in range(count):
        raw = str(data["text"][index] or "").strip()
        if not raw:
            continue
        try:
            conf = float(data["conf"][index])
        except (TypeError, ValueError):
            conf = -1.0
        if conf < 0:
            continue
        key = (int(data["block_num"][index]), int(data["line_num"][index]))
        if current is None:
            current = key
        if key != current:
            if buffer:
                lines.append(" ".join(buffer))
            buffer = []
            current = key
        buffer.append(raw)
        if len(words) < _MAX_WORDS:
            words.append(
                OCRWord(
                    text=raw,
                    confidence=max(0.0, min(conf / 100.0, 1.0)),
                    x=int(round(int(data["left"][index]) * inv)),
                    y=int(round(int(data["top"][index]) * inv)),
                    w=int(round(int(data["width"][index]) * inv)),
                    h=int(round(int(data["height"][index]) * inv)),
                )
            )
    if buffer:
        lines.append(" ".join(buffer))
    text = "\n".join(lines)
    note = ""
    if len(text) > _MAX_CHARS:
        text = text[:_MAX_CHARS]
        note = f"ocr text truncated to {_MAX_CHARS} characters"
    return OCRResult(
        text=text,
        words=words,
        available=True,
        engine="tesseract",
        note=note,
    )
