"""Download optional open-licensed perception files.

This script does not download a language model. The only pinned file is
Tesseract's fast English model from tag 4.1.0 of ``tesseract-ocr/tessdata_fast``,
which that repository distributes under the Apache License 2.0. The file is
about 4 MB. It is written to ``models/tessdata/eng.traineddata`` and is not
part of the git tree.

The geometry UI detector does not need a weight file. An ONNX detector, if
you have one that matches the contract in ``stylus.perception.detect``, is
selected with ``STYLUS_ONNX_DETECTOR`` and is not fetched here.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

TESSDATA_URL = "https://github.com/tesseract-ocr/tessdata_fast/raw/4.1.0/eng.traineddata"
TESSDATA_SHA256 = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
TESSDATA_LICENSE = "Apache-2.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_tessdata(destination: Path, url: str = TESSDATA_URL) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    if destination.is_file() and sha256_file(destination) == TESSDATA_SHA256:
        return destination
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as handle:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    digest = sha256_file(partial)
    if digest != TESSDATA_SHA256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"sha256 mismatch for {url}: {digest}")
    partial.replace(destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download optional Stylus perception weights.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Workspace root. The file lands in models/tessdata/ under this directory.",
    )
    parser.add_argument(
        "--url",
        default=TESSDATA_URL,
        help="Override the pinned URL. The sha256 check still applies, so a different file is rejected.",
    )
    args = parser.parse_args(argv)
    target = args.root / "models" / "tessdata" / "eng.traineddata"
    try:
        path = download_tessdata(target, url=args.url)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"ok {path} sha256={TESSDATA_SHA256} license={TESSDATA_LICENSE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
