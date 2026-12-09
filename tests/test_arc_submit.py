"""The submission file has two attempts and is not uploaded."""

import json
from pathlib import Path

from stylus.arc.submit import write_submission
from stylus.arc.tasks import load_tasks


def test_submission_json_has_two_attempts(tmp_path: Path) -> None:
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "turn.json").write_text(
        json.dumps(
            {
                "train": [{"input": [[1, 2], [3, 4]], "output": [[3, 1], [4, 2]]}],
                "test": [{"input": [[5, 6], [7, 8]], "output": [[7, 5], [8, 6]]}],
            }
        ),
        encoding="utf-8",
    )
    destination = tmp_path / "submission.json"
    write_submission(load_tasks(tasks), destination, seconds_per_task=1.0)
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert list(payload) == ["turn"]
    row = payload["turn"][0]
    assert set(row) == {"attempt_1", "attempt_2"}
    assert row["attempt_1"] == [[7, 5], [8, 6]]
    assert isinstance(row["attempt_2"], list)


def test_notebook_is_marked_offline() -> None:
    notebook = json.loads(
        Path("notebooks/stylus_arc_agi2.ipynb").read_text(encoding="utf-8")
    )
    assert notebook["metadata"]["kaggle"]["internet"] == "off"
    source = "".join(notebook["cells"][0]["source"])
    assert "0/167" in source
    assert "does not call Kaggle" in source
