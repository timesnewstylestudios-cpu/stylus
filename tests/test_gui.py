"""The window builds a chat log and a separate training field when Tk can open."""

from pathlib import Path

import pytest

from stylus.config import load_config
from stylus.session import Session

tk = pytest.importorskip("tkinter")


def _open(tmp_path: Path):
    from stylus.gui import StylusApp

    config = load_config(tmp_path)
    session = Session(config)
    try:
        app = StylusApp(session, config)
    except tk.TclError as exc:
        pytest.skip(f"Tk has no display: {exc}")
    app.root.update_idletasks()
    app.root.update()
    return app, session


def test_chat_and_training_are_separate_widgets(tmp_path: Path) -> None:
    app, session = _open(tmp_path)
    try:
        assert app.chat_log is not app.training_text
        assert app.entry is not app.training_text
        assert app.chat_log.cget("state") == "disabled"
        app.entry.insert(0, "Where is the export button?")
        app._on_send()
        visible = app.chat_log.get("1.0", "end")
        assert "Where is the export button?" in visible
        assert "Task tree" in visible
        assert "withheld" in visible
        assert session.messages[-1].role == "stylus"

        app._rating.set("bad")
        app.training_text.insert("1.0", "You did not look at the screen.")
        app._on_feedback()
        assert session.feedback[-1].rating == "bad"
        assert session.feedback[-1].why == "You did not look at the screen."
        assert app.training_text.get("1.0", "end").strip() == ""
        assert "feedback: 1" in app.status.cget("text")
    finally:
        app.close()


def test_empty_chat_and_empty_feedback_stay_on_screen(tmp_path: Path) -> None:
    app, session = _open(tmp_path)
    try:
        app.entry.insert(0, "   ")
        app._on_send()
        assert "empty" in app.error.cget("text")
        assert session.messages == []
        app.training_text.insert("1.0", "   ")
        app._on_feedback()
        assert "reason" in app.error.cget("text")
        assert session.feedback == []
    finally:
        app.close()
