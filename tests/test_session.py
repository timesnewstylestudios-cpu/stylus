"""Chat and training feedback are stored separately and survive a reload."""

from pathlib import Path

import pytest

from stylus.config import load_config
from stylus.session import RecordingResponder, Session, normalize_rating


def test_chat_round_trip_and_reload(tmp_path: Path) -> None:
    session = Session(load_config(tmp_path), responder=RecordingResponder())
    reply = session.submit_chat("  Speed up the parser.  ")
    assert "No language model is loaded" in reply
    assert session.messages[0].role == "user"
    assert session.messages[0].text == "Speed up the parser."
    assert session.messages[1].role == "stylus"
    assert session.messages[1].text == reply

    item = session.submit_feedback("less good", "It only acknowledged the request.")
    assert item.rating == "less_good"
    assert item.chat_message_id == session.messages[1].id

    again = Session(load_config(tmp_path), responder=RecordingResponder())
    assert [m.text for m in again.messages] == [m.text for m in session.messages]
    assert again.feedback[0].why == "It only acknowledged the request."
    assert "feedback: 1" in again.status_line()


def test_rating_aliases_and_rejections(tmp_path: Path) -> None:
    assert normalize_rating("Less good") == "less_good"
    session = Session(load_config(tmp_path))
    with pytest.raises(ValueError):
        session.submit_chat("   ")
    with pytest.raises(ValueError):
        session.submit_feedback("meh", "no such rating")
    with pytest.raises(ValueError):
        session.submit_feedback("good", "   ")
    session.submit_chat("hello")
    saved = session.submit_feedback("bad", "Wrong task.")
    assert saved.rating == "bad"


def test_feedback_without_a_reply_has_no_message_link(tmp_path: Path) -> None:
    session = Session(load_config(tmp_path))
    item = session.submit_feedback("good", "Starting from an empty transcript.")
    assert item.chat_message_id is None
