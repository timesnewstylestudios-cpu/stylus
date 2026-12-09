"""Decide that a file, a string, or a frame is one of ours.

A match is not new external text. Callers skip the ordinary OCR training
path and, together with a training-field rating, build a self-review example.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from stylus.config import Config
from stylus.outputs.provenance import find_record
from stylus.provenance.mark import read_mark

_HEADER = re.compile(
    r"# stylus-output-v1\s+# id:\s*(?P<id>[0-9a-fA-F]+)\s+# sha256:\s*(?P<sha>[0-9a-fA-F]+)\s+# kind:\s*(?P<kind>[a-z0-9_]+)",
    re.MULTILINE,
)


@dataclass
class Match:
    ident: str
    kind: str
    sha256: str
    sha_ok: bool
    source: str


def match_text(text: str, config: Config | None = None) -> Match | None:
    found = _HEADER.search(text.replace("\r\n", "\n"))
    if found is None:
        return None
    ident = found.group("id")
    kind = found.group("kind")
    digest = found.group("sha")
    body = text.split("\n\n", 1)[1] if "\n\n" in text else ""
    import hashlib

    if len(body.strip()) < 20:
        sha_ok = True
    else:
        sha_ok = hashlib.sha256(body.encode("utf-8")).hexdigest() == digest
    if config is not None:
        record = find_record(config, ident)
        if record is not None:
            kind = str(record.get("kind", kind))
    return Match(ident=ident, kind=kind, sha256=digest, sha_ok=sha_ok, source="header")


def match_image(image: Image.Image, config: Config | None = None) -> Match | None:
    prefix = read_mark(image)
    if prefix is None:
        return None
    ident = prefix
    kind = "video"
    digest = ""
    if config is not None:
        for row in _records_with_prefix(config, prefix):
            ident = str(row["id"])
            kind = str(row.get("kind", "video"))
            digest = str(row.get("sha256", ""))
            break
    return Match(ident=ident, kind=kind, sha256=digest, sha_ok=True, source="watermark")


def match_path(path: Path, config: Config | None = None) -> Match | None:
    path = Path(path)
    if not path.is_file():
        return None
    if path.suffix.lower() in {".txt", ".md", ".diff"}:
        return match_text(path.read_text(encoding="utf-8", errors="replace"), config)
    if path.suffix.lower() == ".mp4":
        import imageio.v2 as imageio

        reader = imageio.get_reader(path)
        try:
            frame = Image.fromarray(reader.get_data(0))
        finally:
            reader.close()
        return match_image(frame, config)
    return None


def reason_about(match: Match, rating: str | None, why: str) -> str:
    lines = [
        f"Recognized Stylus output {match.ident} ({match.kind}) via {match.source}.",
        "This is not new external data. It is not added to the ordinary text examples.",
    ]
    if not match.sha_ok:
        lines.append("The body hash does not match the header. The file changed after it was written.")
    if rating == "bad":
        lines.append(f"Most important: the user marked it bad. Reason: {why}")
        lines.append("Less important: wording the reason did not mention.")
    elif rating == "less_good":
        lines.append(f"Mixed result, marked less good. The correction is: {why}")
    elif rating == "good":
        lines.append(f"The user marked it good. Reason: {why}")
    else:
        lines.append("No training-field rating was attached yet.")
    return "\n".join(lines)


def _records_with_prefix(config: Config, prefix: str) -> list[dict]:
    from stylus.outputs.provenance import read_registry

    return [row for row in read_registry(config) if str(row.get("id", "")).startswith(prefix)]
