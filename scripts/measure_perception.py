"""Measure perception latency and RSS on the machine that runs this script.

The numbers describe this host only. They are not an Intel Celeron N4020
result unless you are sitting at one. Writes JSON next to a short note.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from stylus.perception.detect import detect_ui
from stylus.perception.ocr import TesseractOCR
from stylus.resources import host_summary, rss_mb


def _scene() -> Image.Image:
    image = Image.new("RGB", (1280, 720), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 1240, 680), fill=(240, 240, 240), outline=(20, 20, 20), width=4)
    draw.rectangle((80, 80, 280, 130), fill=(70, 130, 180), outline=(10, 10, 10), width=2)
    draw.rectangle((80, 160, 700, 200), fill=(255, 255, 255), outline=(10, 10, 10), width=2)
    draw.rectangle((80, 230, 140, 290), fill=(180, 60, 40), outline=(10, 10, 10), width=2)
    draw.text((90, 90), "Save", fill=(255, 255, 255))
    return image


def _times(fn, repeats: int) -> dict[str, float]:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "repeats": repeats,
        "min_ms": round(min(samples), 2),
        "median_ms": round(statistics.median(samples), 2),
        "max_ms": round(max(samples), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure perception on this host.")
    parser.add_argument("--output", type=Path, default=Path("docs/measurements/perception_vm.json"))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args(argv)
    image = _scene()
    detect_ui(image)  # warmup, not recorded
    detect = _times(lambda: detect_ui(image), args.repeats)
    elements = detect_ui(image)
    ocr_engine = TesseractOCR()
    sample = ocr_engine.read(image)
    ocr = None
    if sample.available:
        _times(lambda: ocr_engine.read(image), 1)  # warmup
        ocr = _times(lambda: ocr_engine.read(image), max(1, min(args.repeats, 3)))
        ocr["note"] = "tesseract psm 11 on the synthetic 1280x720 scene"
    payload = {
        "measured_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "host": host_summary(),
        "not_the_target_machine": True,
        "target_machine": "Intel Celeron N4020, 2 cores, 1.1 GHz, 4 GB RAM, Windows",
        "image": "1280x720 synthetic UI, drawn rectangles, not a photograph",
        "opencv_threads": 1,
        "elements_found": len(elements),
        "detect_ms": detect,
        "ocr": ocr
        if ocr
        else {"available": False, "note": sample.note or "tesseract did not run"},
        "rss_mb_after": None if rss_mb() is None else round(rss_mb(), 1),
        "method": (
            "time.perf_counter around detect_ui and TesseractOCR.read, "
            "after one unrecorded warmup call. RSS is VmRSS of this process "
            "after the loops, including the Python interpreter and libraries."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    note = args.output.with_suffix(".md")
    detect = payload["detect_ms"]
    ocr = payload["ocr"]
    ocr_line = (
        f"OCR median {ocr['median_ms']} ms (min {ocr['min_ms']}, max {ocr['max_ms']}, {ocr['repeats']} repeats)."
        if "median_ms" in ocr
        else f"OCR did not run: {ocr.get('note', '')}"
    )
    note.write_text(
        "\n".join(
            [
                "# Perception timing",
                "",
                f"Measured at {payload['measured_at']} on `{payload['host']}`.",
                "",
                "This is not an Intel Celeron N4020. The target machine is an N4020 (2 cores, 1.1 GHz, 4 GB RAM). Expect these times to be slower there. Re-run `python scripts/measure_perception.py` on that machine and replace this file with its output.",
                "",
                f"Scene: {payload['image']}. OpenCV threads: {payload['opencv_threads']}. Elements found: {payload['elements_found']}.",
                "",
                f"Geometry detector median {detect['median_ms']} ms (min {detect['min_ms']}, max {detect['max_ms']}, {detect['repeats']} repeats).",
                ocr_line,
                f"Process RSS after the loops: {payload['rss_mb_after']} MiB. That includes the interpreter and the libraries already imported, not only the detector.",
                "",
                payload["method"],
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(args.output)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
