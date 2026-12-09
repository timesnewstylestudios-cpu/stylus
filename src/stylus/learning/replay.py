"""Fixed-capacity replay.

The newest half of the buffer is kept. When the buffer is over capacity, the
lowest-priority example in the older half is dropped. Sampling mixes recent
items with priority-weighted draws from the whole buffer so a high-priority
older example is not forgotten just because newer text arrived.
"""

from __future__ import annotations

import json
import random
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from stylus.persist import atomic_write_text


@dataclass
class Example:
    id: str
    text: str
    domain: str
    kind: str
    priority: float
    rating: str | None = None
    source_id: str = ""


class ReplayBuffer:
    def __init__(self, capacity: int = 2000, path: Path | None = None) -> None:
        if capacity < 2:
            raise ValueError("replay capacity must be at least 2")
        self.capacity = capacity
        self.path = Path(path) if path is not None else None
        self.items: list[Example] = []
        self.load_error = ""
        if self.path is not None:
            self.load()

    def add(
        self,
        text: str,
        domain: str,
        kind: str,
        priority: float = 1.0,
        rating: str | None = None,
        source_id: str = "",
    ) -> Example:
        example = Example(
            id=uuid.uuid4().hex,
            text=text,
            domain=domain,
            kind=kind,
            priority=float(priority),
            rating=rating,
            source_id=source_id,
        )
        self.items.append(example)
        self._trim()
        self.save()
        return example

    def load(self) -> None:
        """Replace memory with the file on disk. A broken file does not raise."""

        if self.path is None or not self.path.is_file():
            return
        try:
            loaded: list[Example] = []
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                loaded.append(
                    Example(
                        id=str(row["id"]),
                        text=str(row["text"]),
                        domain=str(row["domain"]),
                        kind=str(row["kind"]),
                        priority=float(row["priority"]),
                        rating=row.get("rating"),
                        source_id=str(row.get("source_id") or ""),
                    )
                )
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            self.load_error = str(exc)
            self.items = []
            return
        self.items = loaded
        self.load_error = ""
        self._trim()

    def save(self) -> None:
        if self.path is None:
            return
        lines = [json.dumps(asdict(item), ensure_ascii=False) for item in self.items]
        body = ("\n".join(lines) + "\n") if lines else ""
        atomic_write_text(self.path, body)

    def _trim(self) -> None:
        while len(self.items) > self.capacity:
            protect = max(1, len(self.items) // 2)
            older = len(self.items) - protect
            index = min(range(older), key=lambda i: (self.items[i].priority, i))
            del self.items[index]

    def sample_domain(self, domain: str, n: int, rng: random.Random) -> list[Example]:
        pool = [item for item in self.items if item.domain == domain] or list(self.items)
        if not pool or n <= 0:
            return []
        from stylus.native import sample_indices

        priorities = np.array([max(item.priority, 0.01) for item in pool], dtype=np.float64)
        indices = sample_indices(priorities, n, rng.randrange(1, 2**31))
        return [pool[int(index)] for index in indices]

    def domains(self) -> list[str]:
        return sorted({item.domain for item in self.items})
