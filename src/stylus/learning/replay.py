"""Fixed-capacity replay.

The newest half of the buffer is kept. When the buffer is over capacity, the
lowest-priority example in the older half is dropped. Sampling mixes recent
items with priority-weighted draws from the whole buffer so a high-priority
older example is not forgotten just because newer text arrived.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass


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
    def __init__(self, capacity: int = 2000) -> None:
        if capacity < 2:
            raise ValueError("replay capacity must be at least 2")
        self.capacity = capacity
        self.items: list[Example] = []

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
        return example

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
        recent_cut = max(1, len(pool) // 2)
        recent = pool[-recent_cut:]
        chosen: list[Example] = []
        for index in range(n):
            source = recent if index % 2 == 0 else pool
            weights = [max(item.priority, 0.01) for item in source]
            chosen.append(rng.choices(source, weights=weights, k=1)[0])
        return chosen

    def domains(self) -> list[str]:
        return sorted({item.domain for item in self.items})
