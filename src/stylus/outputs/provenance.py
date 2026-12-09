"""Header stamped on every text file Stylus writes.

The sha256 covers the body only, so a reader can check it without trusting
the header. The registry is append-only. Recognition of these tags is a
later step; this module only writes them.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

from stylus.config import Config
from stylus.safety import assert_under_outputs
from stylus.session import utc_now


def stamp(body: str, kind: str) -> tuple[str, str, str]:
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    ident = uuid.uuid4().hex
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


def write_stamped(config: Config, relative: str, body: str, kind: str) -> Path:
    path = assert_under_outputs(config.root, config.outputs_dir / relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    text, ident, digest = stamp(body, kind)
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
