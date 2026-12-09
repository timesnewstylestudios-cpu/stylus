"""Replay and trainer state survive a new process, and a partial write does not replace them."""

from pathlib import Path

import numpy as np

from stylus.config import load_config
from stylus.learning.replay import ReplayBuffer
from stylus.learning.trainer import Trainer
from stylus.persist import atomic_write_text
from stylus.session import Session


def test_replay_round_trip_keeps_priority_order(tmp_path: Path) -> None:
    path = tmp_path / "replay.jsonl"
    first = ReplayBuffer(capacity=4, path=path)
    first.add("OLD-UNIQUE", "english", "chat", priority=5.0)
    for index in range(6):
        first.add(f"flood {index}", "english", "chat", priority=0.2)
    second = ReplayBuffer(capacity=4, path=path)
    assert [item.id for item in second.items] == [item.id for item in first.items]
    assert any(item.text == "OLD-UNIQUE" and item.priority == 5.0 for item in second.items)
    assert second.load_error == ""


def test_trainer_state_survives_restart(tmp_path: Path) -> None:
    from stylus.config import Config

    config = Config(root=tmp_path, max_ram_mb=8192)
    config.ensure_dirs()
    trainer = Trainer(config, backend="numpy", seed=3)
    trainer.observe("the cat sat on the mat.", "english", "chat")
    trainer.burst(seconds=20, max_steps=2)
    assert trainer.steps > 0
    weights = trainer._backend.model.embed.copy()
    nxt = trainer.rng.random()
    again = Trainer(config, backend="numpy", seed=99)
    assert again.steps == trainer.steps
    assert again.examples_seen == trainer.examples_seen
    assert again.last_loss == trainer.last_loss
    assert again.domain_steps["english"] == trainer.domain_steps["english"]
    assert any(item.text == "the cat sat on the mat." for item in again.buffer.items)
    assert np.allclose(again._backend.model.embed, weights)
    assert again.rng.random() == nxt


def test_corrupt_replay_does_not_raise_or_erase_the_file(tmp_path: Path) -> None:
    path = tmp_path / "replay.jsonl"
    path.write_text("{not json\n", encoding="utf-8")
    buffer = ReplayBuffer(capacity=4, path=path)
    assert buffer.items == []
    assert buffer.load_error
    assert path.read_text(encoding="utf-8") == "{not json\n"


def test_partial_temp_file_does_not_replace_the_real_one(tmp_path: Path) -> None:
    path = tmp_path / "replay.jsonl"
    path.write_text("keep\n", encoding="utf-8")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("partial", encoding="utf-8")
    assert path.read_text(encoding="utf-8") == "keep\n"
    atomic_write_text(path, "full\n")
    assert path.read_text(encoding="utf-8") == "full\n"
    assert not temporary.exists()


def test_status_line_shows_the_workspace(tmp_path: Path) -> None:
    config = load_config(tmp_path)
    session = Session(config)
    assert str(config.root) in session.status_line()


def test_gui_close_saves_without_a_burst(tmp_path: Path) -> None:
    import pytest

    tk = pytest.importorskip("tkinter")
    from stylus.gui import StylusApp

    config = load_config(tmp_path)
    session = Session(config)
    try:
        app = StylusApp(session, config)
    except tk.TclError as exc:
        pytest.skip(str(exc))
    try:
        trainer = session.responder.trainer
        trainer.steps = 7
        trainer.last_loss = 1.25
        trainer.domain_steps["english"] = 3
        app.root.update()
        assert str(config.root) in app.status.cget("text")
    finally:
        app.close()
    again = Trainer(config, backend=trainer.backend_name)
    assert again.steps == 7
    assert again.last_loss == 1.25
    assert again.domain_steps["english"] == 3
