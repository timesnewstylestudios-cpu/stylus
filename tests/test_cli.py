"""Headless commands record a turn without opening a window."""

from pathlib import Path

import pytest

from stylus.cli import main
from stylus.config import load_config
from stylus.session import Session


def test_chat_and_feedback_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--root", str(tmp_path), "chat", "Note this sentence."])
    assert code == 0
    printed = capsys.readouterr().out
    assert "Task tree" in printed
    assert "withheld" in printed

    code = main(
        [
            "--root",
            str(tmp_path),
            "feedback",
            "--rating",
            "good",
            "--why",
            "The acknowledgement was honest.",
        ]
    )
    assert code == 0
    session = Session(load_config(tmp_path))
    assert session.messages[0].text == "Note this sentence."
    assert session.feedback[0].rating == "good"


def test_feedback_rejects_unknown_rating(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--root", str(tmp_path), "feedback", "--rating", "great", "--why", "no"])
    assert code == 2
    assert "rating" in capsys.readouterr().err
