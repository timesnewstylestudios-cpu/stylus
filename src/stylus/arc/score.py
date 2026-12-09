"""ARC-AGI-2 public scoring.

The ARC Prize 2026 ARC-AGI-2 page says: predict exactly two outputs for every
test input grid; if either matches the ground truth exactly, that output
scores 1, otherwise 0. The reported score is the average over test outputs.
A cell that differs, or a wrong height or width, scores 0 for that output.
There is no partial credit.

This module never sends a grid anywhere. It only compares local arrays.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from stylus.arc.ranker import ArcRanker
from stylus.arc.search import solve_task
from stylus.arc.tasks import Grid, Task, grid_to_list


@dataclass
class ScoreReport:
    test_outputs: int
    correct_outputs: int
    tasks: int
    tasks_fully_correct: int
    solved_train: int
    seconds: float

    @property
    def output_accuracy(self) -> float:
        if self.test_outputs == 0:
            return 0.0
        return self.correct_outputs / self.test_outputs

    @property
    def task_accuracy(self) -> float:
        if self.tasks == 0:
            return 0.0
        return self.tasks_fully_correct / self.tasks

    def as_text(self) -> str:
        return (
            f"test outputs: {self.correct_outputs}/{self.test_outputs} "
            f"({self.output_accuracy:.1%})\n"
            f"tasks fully correct: {self.tasks_fully_correct}/{self.tasks} "
            f"({self.task_accuracy:.1%})\n"
            f"demonstration pairs solved: {self.solved_train}/{self.tasks}\n"
            f"seconds: {self.seconds:.2f}\n"
            "Rule: 2 attempts per test output, exact grid match, no partial credit. "
            "Score is the mean over test outputs, which is the ARC Prize 2026 "
            "ARC-AGI-2 wording. This is a local run, not a leaderboard score."
        )


def score_tasks(
    tasks: list[Task],
    ranker: ArcRanker | None = None,
    *,
    seconds_per_task: float = 0.5,
    max_programs: int = 2500,
    learn: bool = True,
) -> ScoreReport:
    ranker = ranker or ArcRanker()
    correct = 0
    outputs = 0
    full = 0
    solved_train = 0
    started = time.perf_counter()
    for task in tasks:
        result = solve_task(
            task,
            ranker,
            seconds=seconds_per_task,
            max_programs=max_programs,
            learn=learn,
        )
        if result.solved_train:
            solved_train += 1
        task_ok = True
        for pair, guesses in zip(task.test, result.attempts, strict=True):
            outputs += 1
            hit = pair.output is not None and _matches(pair.output, guesses)
            correct += int(hit)
            task_ok = task_ok and hit
        full += int(bool(task_ok) and bool(task.test))
    return ScoreReport(
        test_outputs=outputs,
        correct_outputs=correct,
        tasks=len(tasks),
        tasks_fully_correct=full,
        solved_train=solved_train,
        seconds=time.perf_counter() - started,
    )


def _matches(expected: Grid, guesses: list[list[list[int]]]) -> bool:
    target = grid_to_list(expected)
    return any(guess == target for guess in guesses[:2])
