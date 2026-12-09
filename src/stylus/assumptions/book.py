"""Load and lock assumption files.

One file per aspect. Header lines name the aspect, a confidence, and whether
the text is an initial hypothesis, a learned proposal, or a user edit.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Assumption:
    aspect: str
    confidence: float
    source: str
    body: str
    locked: bool
    path: Path
    content_hash: str
    confidence_stated: bool = False


class AssumptionBook:
    def __init__(
        self,
        directory: Path,
        on_user_edit=None,
        locks_path: Path | None = None,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.on_user_edit = on_user_edit
        self.locks_path = Path(locks_path) if locks_path is not None else self.directory.parent / "data" / "assumption_locks.json"
        self.aspects: dict[str, Assumption] = {}
        self._own_hashes: set[str] = set()
        self._lock = threading.Lock()

    def load_all(self) -> None:
        with self._lock:
            self.aspects = {}
            for path in sorted(self.directory.glob("*.txt")):
                self._remember(self._parse(path), external=False)

    def get(self, aspect: str) -> Assumption | None:
        return self.aspects.get(aspect)

    def reload_external(self, path: Path) -> Assumption | None:
        """Reload a file. External edits lock the aspect and notify."""

        path = Path(path)
        if not path.is_file():
            return None
        parsed = self._parse(path)
        external = parsed.content_hash not in self._own_hashes
        if external and not parsed.confidence_stated:
            parsed.confidence = max(parsed.confidence, 0.9)
        with self._lock:
            self._remember(parsed, external=external)
            stored = self.aspects[parsed.aspect]
        if external and self.on_user_edit is not None:
            self.on_user_edit(stored)
        return stored

    def propose_learned(self, aspect: str, body: str, confidence: float) -> bool:
        """Write a learned belief unless the user has locked this aspect."""

        current = self.aspects.get(aspect)
        if current is not None and current.locked:
            return False
        self._write(aspect, body.strip(), confidence, source="learned", locked=False)
        return True

    def relevant(self, text: str, limit: int = 3) -> list[Assumption]:
        words = {word for word in _words(text) if len(word) > 3}
        if not words:
            return []
        scored: list[tuple[int, Assumption]] = []
        for item in self.aspects.values():
            haystack = set(_words(item.aspect.replace("_", " ") + " " + item.body))
            score = len(words & haystack)
            if score:
                scored.append((score, item))
        scored.sort(key=lambda pair: (-pair[0], -pair[1].confidence, pair[1].aspect))
        return [item for _score, item in scored[:limit]]

    def _write(self, aspect: str, body: str, confidence: float, source: str, locked: bool) -> None:
        path = self.directory / f"{_safe_name(aspect)}.txt"
        confidence = max(0.0, min(float(confidence), 1.0))
        text = (
            "# stylus-assumption\n"
            f"# aspect: {aspect}\n"
            f"# confidence: {confidence:.2f}\n"
            f"# source: {source}\n"
            f"# locked: {'true' if locked else 'false'}\n"
            "\n"
            f"{body.strip()}\n"
        )
        path.write_text(text, encoding="utf-8")
        self._own_hashes.add(_hash(text))
        with self._lock:
            self._remember(self._parse(path), external=False)

    def _remember(self, item: Assumption, external: bool) -> None:
        locks = _read_locks(self.locks_path)
        if item.aspect in locks or item.source == "user_edit" or item.locked:
            item.locked = True
        if external:
            item.locked = True
            item.source = "user_edit"
            locks[item.aspect] = item.content_hash
            _write_locks(self.locks_path, locks)
        self.aspects[item.aspect] = item

    def _parse(self, path: Path) -> Assumption:
        raw = path.read_text(encoding="utf-8")
        aspect = path.stem
        confidence = 0.5
        source = "initial"
        locked = False
        saw_confidence = False
        body: list[str] = []
        for line in raw.splitlines():
            if line.startswith("# aspect:"):
                aspect = line.split(":", 1)[1].strip() or aspect
            elif line.startswith("# confidence:"):
                saw_confidence = True
                try:
                    confidence = float(line.split(":", 1)[1].strip())
                except ValueError:
                    confidence = 0.5
            elif line.startswith("# source:"):
                source = line.split(":", 1)[1].strip() or source
            elif line.startswith("# locked:"):
                locked = line.split(":", 1)[1].strip().lower() == "true"
            elif line.startswith("# stylus-assumption"):
                continue
            else:
                body.append(line)
        text = "\n".join(body).strip()
        if not saw_confidence and source == "user_edit":
            confidence = 0.9
        return Assumption(
            aspect=aspect,
            confidence=max(0.0, min(confidence, 1.0)),
            source=source,
            body=text,
            locked=locked,
            path=path,
            content_hash=_hash(raw),
            confidence_stated=saw_confidence,
        )


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_name(aspect: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in aspect.strip())
    return cleaned or "assumption"


def _words(text: str) -> list[str]:
    return ["".join(ch for ch in word.lower() if ch.isalnum()) for word in text.split()]


def _read_locks(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(key): str(value) for key, value in data.items()}


def _write_locks(path: Path, locks: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(locks, indent=2, sort_keys=True) + "\n", encoding="utf-8")
