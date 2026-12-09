"""Full-screen capture.

``monitors[0]`` in mss is the virtual screen that spans every display.
That is the periodic full-screen grab. Tests use :class:`ImageGrabber`
or a stand-in mss module so no real display is required.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from stylus.perception.types import CapturedFrame


def grab_fullscreen() -> CapturedFrame:
    """Grab the full virtual screen once. Raises if mss cannot open a display."""

    import mss

    with mss.mss() as sct:
        monitor = sct.monitors[0]
        raw = sct.grab(monitor)
        image = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        return CapturedFrame(
            image=image,
            monitor={
                "left": int(monitor.get("left", 0)),
                "top": int(monitor.get("top", 0)),
                "width": int(monitor.get("width", image.width)),
                "height": int(monitor.get("height", image.height)),
            },
        )


class ImageGrabber:
    """Return one image, as if it were the screen. Used by tests and ``--image``."""

    def __init__(self, image: Image.Image) -> None:
        self.image = image

    def grab(self) -> CapturedFrame:
        image = self.image.copy()
        return CapturedFrame(
            image=image,
            monitor={"left": 0, "top": 0, "width": image.width, "height": image.height},
        )


def grabber_for_path(path: Path) -> ImageGrabber:
    return ImageGrabber(Image.open(path).convert("RGB"))
