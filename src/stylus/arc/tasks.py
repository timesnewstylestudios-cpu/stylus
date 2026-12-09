"""ARC-AGI-1 and ARC-AGI-2 JSON task files.

A grid is a rectangle of integers 0 through 9. A task has demonstration
pairs (``train``) and test pairs. The solver may read test inputs. It must
not read test outputs; scoring does that separately.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

Grid = tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Pair:
    input: Grid
    output: Grid | None


@dataclass(frozen=True)
class Task:
    task_id: str
    train: tuple[Pair, ...]
    test: tuple[Pair, ...]
    path: Path | None = None


def as_grid(raw: list) -> Grid:
    if not raw or not isinstance(raw, list):
        raise ValueError("a grid must be a non-empty list of rows")
    width = len(raw[0])
    if width == 0 or width > 30 or len(raw) > 30:
        raise ValueError("grid size must be from 1x1 to 30x30")
    rows = []
    for row in raw:
        if len(row) != width:
            raise ValueError("grid rows must be the same length")
        cells = []
        for cell in row:
            value = int(cell)
            if value < 0 or value > 9:
                raise ValueError("grid cells must be integers 0 through 9")
            cells.append(value)
        rows.append(tuple(cells))
    return tuple(rows)


def grid_to_list(grid: Grid) -> list[list[int]]:
    return [list(row) for row in grid]


def load_task(path: Path) -> Task:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    train = tuple(Pair(as_grid(pair["input"]), as_grid(pair["output"])) for pair in raw["train"])
    test = []
    for pair in raw["test"]:
        output = as_grid(pair["output"]) if "output" in pair and pair["output"] is not None else None
        test.append(Pair(as_grid(pair["input"]), output))
    return Task(task_id=Path(path).stem, train=train, test=tuple(test), path=Path(path))


def load_tasks(directory: Path) -> list[Task]:
    folder = Path(directory)
    return [load_task(path) for path in sorted(folder.glob("*.json"))]
