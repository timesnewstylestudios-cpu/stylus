"""Write an ARC-AGI-2 submission file. Nothing is uploaded.

The ARC Prize 2026 ARC-AGI-2 track asks for exactly two outputs per test
input. The JSON shape used by that track's public materials is::

    {"<task_id>": [{"attempt_1": grid, "attempt_2": grid}, ...]}

One object per test input, in order. Grids are lists of lists of ints.
"""

from __future__ import annotations

import json
from pathlib import Path

from stylus.arc.ranker import ArcRanker
from stylus.arc.search import solve_task
from stylus.arc.tasks import Task


def build_submission(
    tasks: list[Task],
    ranker: ArcRanker | None = None,
    *,
    seconds_per_task: float = 0.5,
    max_programs: int = 2500,
) -> dict:
    ranker = ranker or ArcRanker()
    submission: dict[str, list[dict[str, list[list[int]]]]] = {}
    for task in tasks:
        result = solve_task(
            task,
            ranker,
            seconds=seconds_per_task,
            max_programs=max_programs,
            learn=False,
        )
        rows = []
        for guesses in result.attempts:
            first = guesses[0]
            second = guesses[1] if len(guesses) > 1 else guesses[0]
            rows.append({"attempt_1": first, "attempt_2": second})
        submission[task.task_id] = rows
    return submission


def write_submission(tasks: list[Task], path: Path, **kwargs) -> dict:
    payload = build_submission(tasks, **kwargs)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload), encoding="utf-8")
    return payload
