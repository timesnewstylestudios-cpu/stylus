"""One observation cycle: grab, read, detect, store."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from stylus.config import Config
from stylus.perception.capture import ImageGrabber, grab_fullscreen
from stylus.perception.detect import detect_ui
from stylus.perception.ocr import TesseractOCR, find_tessdata
from stylus.perception.store import ObservationStore
from stylus.perception.types import Observation


class PerceptionPipeline:
    def __init__(
        self,
        config: Config,
        grabber=None,
        ocr: TesseractOCR | None = None,
        store: ObservationStore | None = None,
    ) -> None:
        self.config = config
        self.grabber = grabber if grabber is not None else _Screen()
        self.ocr = ocr if ocr is not None else TesseractOCR(find_tessdata(config.root))
        self.store = store if store is not None else ObservationStore(config)

    def once(self) -> Observation:
        frame = self.grabber.grab()
        ocr = self.ocr.read(frame.image)
        elements = detect_ui(frame.image, onnx_path=self.config.onnx_detector)
        return self.store.add(frame.image, ocr, elements)


class _Screen:
    def grab(self):
        return grab_fullscreen()


def observe_once(config: Config, image_path: Path | None = None) -> Observation:
    grabber = None
    if image_path is not None:
        grabber = ImageGrabber(Image.open(image_path).convert("RGB"))
    pipeline = PerceptionPipeline(config, grabber=grabber)
    return pipeline.once()
