"""Header stamped on every text file Stylus writes.

The sha256 covers the body only, so a reader can check it without trusting
the header. The registry is append-only. Recognition lives in
``stylus.provenance``.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

from stylus.config import Config
from stylus.safety import assert_under_outputs
from stylus.session import utc_now


def stamp(body: str, kind: str, ident: str | None = None) -> tuple[str, str, str]:
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    ident = ident or uuid.uuid4().hex
    created = utc_now()
    header = (
        "# stylus-output-v1\n"
        f"# id: {ident}\n"
        f"# sha256: {digest}\n"
        f"# kind: {kind}\n"
        f"# created: {created}\n"
        "#\n"
        "# Stylus wrote this file. It did not edit source and it did not\n"
        "# perform any desktop action described here.\n"
        "\n"
    )
    return header + body, ident, digest


def write_stamped(
    config: Config,
    relative: str,
    body: str,
    kind: str,
    ident: str | None = None,
) -> Path:
    path = assert_under_outputs(config.root, config.outputs_dir / relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    text, ident, digest = stamp(body, kind, ident)
    path.write_text(text, encoding="utf-8")
    record = {
        "id": ident,
        "sha256": digest,
        "kind": kind,
        "path": str(path),
        "created": utc_now(),
    }
    registry = config.outputs_dir / "registry.jsonl"
    with registry.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def read_registry(config: Config) -> list[dict]:
    registry = config.outputs_dir / "registry.jsonl"
    if not registry.is_file():
        return []
    rows = []
    for line in registry.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def find_record(config: Config, ident: str) -> dict | None:
    for row in reversed(read_registry(config)):
        if row.get("id") == ident:
            return row
    return None
