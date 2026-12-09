"""Download public ARC-AGI-2 JSON tasks.

The data repository is Apache-2.0. This script does not download a language
model and does not call the ARC-AGI-3 hosted API. Files land under
``models/arc/`` and are gitignored. Solving never needs the network; run this
once, then disconnect.
"""

from __future__ import annotations

import argparse
import io
import tarfile
import urllib.request
from pathlib import Path

# Pinned so a later commit cannot silently change the eval set we score.
COMMIT = "f3283f727488ad98fe575ea6a5ac981e4a188e49"
URL = f"https://github.com/arcprize/ARC-AGI-2/archive/{COMMIT}.tar.gz"
LICENSE = "Apache-2.0"
PREFIX = f"ARC-AGI-2-{COMMIT}/data/"


def download(root: Path, url: str = URL) -> Path:
    destination = root / "models" / "arc"
    destination.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read()
    archive = tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz")
    for member in archive.getmembers():
        if not member.isfile() or not member.name.startswith(PREFIX) or not member.name.endswith(".json"):
            continue
        relative = member.name[len(PREFIX):]
        target = destination / relative
        if ".." in Path(relative).parts:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        extracted = archive.extractfile(member)
        if extracted is None:
            continue
        target.write_bytes(extracted.read())
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download public ARC-AGI-2 JSON tasks.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    path = download(args.root)
    print(f"ok {path} commit={COMMIT} license={LICENSE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
