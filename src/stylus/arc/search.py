"""Shortest-program search over the grid DSL.

The task tree is written out explicitly. The network ranker only orders
programs of the same length. Two attempts are kept when they disagree.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from stylus.arc.dsl import Op, apply_program, color_ops, geometric_ops
from stylus.arc.ranker import ArcRanker
from stylus.arc.tasks import Grid, Task, grid_to_list


@dataclass
class SolveResult:
    attempts: list[list[list[list[int]]]]
    programs: list[str]
    tree: str
    examined: int
    seconds: float
    solved_train: bool


def decomposition(task: Task) -> str:
    return "\n".join(
        [
            f"1 Match the {len(task.train)} demonstration pair(s) of {task.task_id}.  [arc, planner confidence 0.40]",
            "1.1 Enumerate programs in the grid DSL, shortest first.",
            "1.2 Keep a program only when every demonstration output matches exactly.",
            "1.3 Break remaining ties with the local ranker. An untrained ranker changes nothing.",
            "1.4 Emit at most two distinct grids for each test input. Do not read test outputs.",
        ]
    )


def solve_task(
    task: Task,
    ranker: ArcRanker | None = None,
    *,
    seconds: float = 1.0,
    max_programs: int = 4000,
    learn: bool = True,
) -> SolveResult:
    ranker = ranker or ArcRanker()
    started = time.perf_counter()
    ops = _ops_for(task)
    fitting: list[tuple[Op, ...]] = []
    examined = 0
    identity: tuple[Op, ...] = ()
    if _fits(task, identity):
        fitting.append(identity)
    examined += 1
    for op in ops:
        if examined >= max_programs or time.perf_counter() - started > seconds:
            break
        program = (op,)
        examined += 1
        if _fits(task, program):
            fitting.append(program)
    geometric = [op for op in ops if not op.name.startswith("replace_")]
    for first in geometric:
        if examined >= max_programs or time.perf_counter() - started > seconds:
            break
        for second in geometric:
            if examined >= max_programs or time.perf_counter() - started > seconds:
                break
            program = (first, second)
            examined += 1
            if _fits(task, program):
                fitting.append(program)
    fitting.sort(key=lambda program: (len(program), -ranker.score(program), _label(program)))
    if fitting and learn:
        ranker.update(fitting[0], True)
    attempts = []
    for pair in task.test:
        guesses: list[list[list[int]]] = []
        for program in fitting:
            predicted = apply_program(pair.input, program)
            if predicted is None:
                continue
            rendered = grid_to_list(predicted)
            if rendered not in guesses:
                guesses.append(rendered)
            if len(guesses) == 2:
                break
        if not guesses:
            guesses.append(grid_to_list(pair.input))
        attempts.append(guesses[:2])
    elapsed = time.perf_counter() - started
    return SolveResult(
        attempts=attempts,
        programs=[_label(program) or "identity" for program in fitting[:2]],
        tree=decomposition(task),
        examined=examined,
        seconds=elapsed,
        solved_train=bool(fitting),
    )


def _ops_for(task: Task) -> list[Op]:
    inputs = [pair.input for pair in task.train]
    return geometric_ops() + color_ops(inputs)


def _fits(task: Task, program: tuple[Op, ...]) -> bool:
    for pair in task.train:
        predicted = apply_program(pair.input, program)
        if predicted is None or predicted != pair.output:
            return False
    return True


def _label(program: tuple[Op, ...]) -> str:
    return " then ".join(op.name for op in program)
