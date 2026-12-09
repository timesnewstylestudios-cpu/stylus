"""A few dozen weights that only break ties between equal-length programs.

The vector is one count per DSL family plus the program length. Weights start
at zero, so an untrained ranker does not change minimal-description order.
Updates use programs that fit a task's own demonstration pairs. Test outputs
are never the training signal.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from stylus.arc.dsl import Op
from stylus.persist import atomic_savez

FAMILIES = (
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "transpose",
    "crop",
    "gravity_down",
    "gravity_up",
    "gravity_left",
    "gravity_right",
    "scale2",
    "replace",
)


def family(name: str) -> str:
    if name.startswith("replace_"):
        return "replace"
    return name


class ArcRanker:
    def __init__(self) -> None:
        self.weights = np.zeros(len(FAMILIES) + 1, dtype=np.float64)
        self.updates = 0

    def features(self, program: tuple[Op, ...]) -> np.ndarray:
        vector = np.zeros(len(FAMILIES) + 1, dtype=np.float64)
        vector[-1] = float(len(program))
        for op in program:
            key = family(op.name)
            if key in FAMILIES:
                vector[FAMILIES.index(key)] += 1.0
        return vector

    def score(self, program: tuple[Op, ...]) -> float:
        return float(self.weights @ self.features(program))

    def update(self, program: tuple[Op, ...], solved: bool, learning_rate: float = 0.05) -> None:
        vector = self.features(program)
        prediction = 1.0 / (1.0 + math.exp(-float(np.clip(self.weights @ vector, -20, 20))))
        label = 1.0 if solved else 0.0
        self.weights = self.weights + learning_rate * (label - prediction) * vector
        self.updates += 1

    def save(self, path: Path) -> None:
        atomic_savez(
            path,
            weights=self.weights.astype(np.float64),
            updates=np.asarray([self.updates], dtype=np.int64),
        )

    def load(self, path: Path) -> None:
        if not Path(path).is_file():
            return
        data = np.load(path)
        self.weights = np.asarray(data["weights"], dtype=np.float64).copy()
        self.updates = int(data["updates"][0])
