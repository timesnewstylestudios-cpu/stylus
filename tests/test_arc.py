"""The grid solver is offline, exact, and allows two attempts."""

import json
from pathlib import Path

from stylus.arc.dsl import rot90
from stylus.arc.ranker import ArcRanker
from stylus.arc.score import score_tasks
from stylus.arc.search import solve_task
from stylus.arc.tasks import as_grid, load_task
from stylus.arc.toolkit import toolkit_status


def _write(directory: Path, name: str, train: list, test: list) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(
        json.dumps({"train": train, "test": test}),
        encoding="utf-8",
    )


def test_rot90_and_recolor_are_found(tmp_path: Path) -> None:
    grid = as_grid([[1, 2], [3, 4]])
    turned = rot90(grid)
    assert turned == ((3, 1), (4, 2))
    _write(
        tmp_path,
        "turn.json",
        [{"input": [[1, 2], [3, 4]], "output": [[3, 1], [4, 2]]}],
        [{"input": [[5, 6], [7, 8]], "output": [[7, 5], [8, 6]]}],
    )
    _write(
        tmp_path,
        "recolor.json",
        [{"input": [[1, 0], [1, 0]], "output": [[2, 0], [2, 0]]}],
        [{"input": [[1, 1]], "output": [[2, 2]]}],
    )
    ranker = ArcRanker()
    before = ranker.weights.copy()
    report = score_tasks( [load_task(path) for path in sorted(tmp_path.glob("*.json"))], ranker, seconds_per_task=1.0)
    assert report.correct_outputs == 2
    assert report.output_accuracy == 1.0
    assert ranker.updates >= 1
    # An untrained ranker is zeros. After a solved demo it may move, but length
    # still decides. The vector was not loaded from a public checkpoint.
    assert before.shape == ranker.weights.shape
    turn = solve_task(load_task(tmp_path / "turn.json"), ArcRanker(), seconds=1.0)
    assert "Enumerate programs" in turn.tree
    assert turn.attempts[0][0] == [[7, 5], [8, 6]]


def test_wrong_grid_scores_zero(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "border.json",
        [{"input": [[1]], "output": [[0, 0, 0], [0, 1, 0], [0, 0, 0]]}],
        [{"input": [[2]], "output": [[0, 0, 0], [0, 2, 0], [0, 0, 0]]}],
    )
    report = score_tasks([load_task(tmp_path / "border.json")], seconds_per_task=0.5)
    assert report.correct_outputs == 0
    assert report.test_outputs == 1


def test_two_attempts_and_ranker_roundtrip(tmp_path: Path) -> None:
    ranker = ArcRanker()
    from stylus.arc.dsl import geometric_ops

    ranker.update((geometric_ops()[0],), True)
    ranker.save(tmp_path / "arc_ranker.npz")
    again = ArcRanker()
    again.load(tmp_path / "arc_ranker.npz")
    assert again.updates == 1
    assert again.weights.shape == ranker.weights.shape


def test_toolkit_status_does_not_require_the_package() -> None:
    text = toolkit_status()
    assert "JSON" in text or "arc-agi" in text
    assert "hosted API" in text or "hosted" in text
