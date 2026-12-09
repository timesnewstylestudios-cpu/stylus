"""Capture, OCR, UI detection, and the observation log. No live display."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from stylus.config import load_config
from stylus.perception.capture import grab_fullscreen
from stylus.perception.detect import detect_onnx, detect_ui
from stylus.perception.ocr import TesseractOCR
from stylus.perception.pipeline import PerceptionPipeline
from stylus.perception.service import CaptureService
from stylus.perception.store import ObservationStore, frame_fingerprint
from stylus.perception.types import OCRResult
from stylus.session import Session

ROOT = Path(__file__).resolve().parents[1]


def _ui_image() -> Image.Image:
    image = Image.new("RGB", (800, 600), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 30, 770, 570), fill=(236, 236, 236), outline=(20, 20, 20), width=3)
    draw.rectangle((80, 80, 220, 124), fill=(70, 130, 180), outline=(10, 10, 10), width=2)
    draw.rectangle((80, 160, 560, 196), fill=(255, 255, 255), outline=(10, 10, 10), width=2)
    draw.rectangle((80, 240, 128, 288), fill=(190, 70, 50), outline=(10, 10, 10), width=2)
    return image


def _center_inside(element, box: tuple[int, int, int, int]) -> bool:
    cx = element.x + element.w / 2
    cy = element.y + element.h / 2
    x0, y0, x1, y1 = box
    return x0 <= cx <= x1 and y0 <= cy <= y1


def test_geometry_finds_window_button_field_and_icon() -> None:
    found = detect_ui(_ui_image())
    kinds = {item.kind for item in found}
    assert {"window", "button", "text_field", "icon"} <= kinds
    assert all(item.source == "geometry" for item in found)
    assert any(item.kind == "button" and _center_inside(item, (80, 80, 220, 124)) for item in found)
    assert any(item.kind == "text_field" and _center_inside(item, (80, 160, 560, 196)) for item in found)
    assert any(item.kind == "icon" and _center_inside(item, (80, 240, 128, 288)) for item in found)
    assert any(item.kind == "window" and _center_inside(item, (30, 30, 770, 570)) for item in found)


def test_mss_grabber_reads_virtual_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    pixels = bytes([10, 20, 30, 255]) * 4

    class Raw:
        size = (2, 2)
        bgra = pixels

    class Sct:
        monitors = [
            {"left": 0, "top": 0, "width": 4, "height": 4},
            {"left": 1, "top": 1, "width": 2, "height": 2},
        ]

        def grab(self, monitor):
            self.grabbed = monitor
            return Raw()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    sct = Sct()

    class FakeMss:
        @staticmethod
        def mss():
            return sct

    monkeypatch.setitem(sys.modules, "mss", FakeMss)
    frame = grab_fullscreen()
    assert sct.grabbed is sct.monitors[0]
    assert frame.image.size == (2, 2)
    assert frame.image.getpixel((0, 0)) == (30, 20, 10)


def test_missing_tesseract_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import pytesseract

    def boom(*_args, **_kwargs):
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(pytesseract, "image_to_data", boom)
    result = TesseractOCR().read(Image.new("RGB", (32, 32), "white"))
    assert result.available is False
    assert result.text == ""
    assert "not found" in result.note


def test_tesseract_reads_a_large_word() -> None:
    import pytesseract

    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:
        pytest.skip(f"tesseract binary not installed: {exc}")
    font_path = next(
        (
            path
            for path in (
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
                Path(r"C:\Windows\Fonts\arialbd.ttf"),
                Path(r"C:\Windows\Fonts\arial.ttf"),
            )
            if path.is_file()
        ),
        None,
    )
    if font_path is None:
        pytest.skip("no large font available for the OCR fixture")
    image = Image.new("RGB", (480, 160), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 36), "HELLO", fill="black", font=ImageFont.truetype(str(font_path), 72))
    result = TesseractOCR().read(image)
    assert result.available is True
    assert "HELLO" in result.text.upper()


def test_observation_is_compact_and_reloads(tmp_path: Path) -> None:
    image = _ui_image().resize((1000, 750))
    store = ObservationStore(load_config(tmp_path))

    class Reader:
        def read(self, _image):
            return OCRResult(text="Export report", words=[], available=True, engine="fake", note="")

    pipeline = PerceptionPipeline(
        load_config(tmp_path),
        grabber=type("G", (), {"grab": lambda self: type("F", (), {"image": image})()})(),
        ocr=Reader(),
        store=store,
    )
    observation = pipeline.once()
    assert observation.ocr_text == "Export report"
    assert observation.width == 1000
    frame = Path(observation.frame_path)
    raw_bytes = 1000 * 750 * 3
    assert frame.stat().st_size < raw_bytes / 10
    assert frame.stat().st_size < 200_000
    again = store.latest(1)[0]
    assert again.id == observation.id
    assert again.frame_sha256 == frame_fingerprint(image)
    assert any(item["kind"] == "button" for item in again.elements)


def test_capture_loop_stops(tmp_path: Path) -> None:
    class Obs:
        id = "fixed"

    class Pipe:
        def once(self):
            return Obs()

    session = Session(load_config(tmp_path))
    service = CaptureService(load_config(tmp_path), session, pipeline=Pipe())
    service.interval = 0.05
    service.start()
    deadline = time.time() + 2
    while service.seen < 2 and time.time() < deadline:
        time.sleep(0.02)
    service.stop()
    assert service.seen >= 2
    assert "observations:" in session.status_line()


def test_observe_cli_uses_a_file(tmp_path: Path) -> None:
    from stylus.cli import main

    image_path = tmp_path / "screen.png"
    _ui_image().save(image_path)
    code = main(["--root", str(tmp_path), "observe", "--image", str(image_path)])
    assert code == 0
    store = ObservationStore(load_config(tmp_path))
    assert len(store.latest()) == 1


def test_onnx_constant_boxes(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    value = np.array([[4, 4, 8, 8, 0.91, 1]], dtype=np.float32)
    node = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["boxes"],
        value=helper.make_tensor(
            name="const_boxes",
            data_type=TensorProto.FLOAT,
            dims=list(value.shape),
            vals=value.flatten().tolist(),
        ),
    )
    graph = helper.make_graph(
        [node],
        "tiny",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [1, 6])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    path = tmp_path / "tiny.onnx"
    onnx.save(model, path)
    image = Image.new("RGB", (320, 160), "white")
    found = detect_onnx(image, path)
    assert len(found) == 1
    assert found[0].kind == "button"
    assert found[0].source == "onnx"
    # Input space is 32x32. x=4 on a 320-wide image is 40.
    assert found[0].x == 40
    assert found[0].y == 20
    assert found[0].w == 80
    assert found[0].h == 40


def test_rss_is_reported_on_linux() -> None:
    from stylus.resources import rss_mb

    value = rss_mb()
    if Path("/proc/self/status").is_file():
        assert value is not None and value > 0


def test_download_script_rejects_a_bad_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("download_weights", ROOT / "scripts" / "download_weights.py")
    assert spec is not None and spec.loader is not None
    download_weights = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(download_weights)

    payload = tmp_path / "bad.partial"
    payload.write_bytes(b"not the model")

    class Response:
        def read(self, _n):
            if not hasattr(self, "_done"):
                self._done = True
                return b"not the model"
            return b""

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(download_weights.urllib.request, "urlopen", lambda *a, **k: Response())
    with pytest.raises(RuntimeError, match="sha256"):
        download_weights.download_tessdata(tmp_path / "eng.traineddata", url="http://example.invalid/eng")
    assert download_weights.TESSDATA_SHA256 == "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
    assert len(download_weights.TESSDATA_SHA256) == 64
