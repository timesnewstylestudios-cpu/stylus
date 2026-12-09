"""Assumption files reload, and a user edit beats a learned rewrite."""

import time
from pathlib import Path

from stylus.assumptions.book import AssumptionBook
from stylus.assumptions.watcher import AssumptionWatcher

ROOT = Path(__file__).resolve().parents[1]

_INITIAL = """# stylus-assumption
# aspect: how_menus_work
# confidence: 0.25
# source: initial
# locked: false

Menus are rectangular lists.
"""

_LEARNED = "A menu is only a title bar."

_USER = """# stylus-assumption
# aspect: how_menus_work
# confidence: 0.20
# source: initial
# locked: false

The user says menus open downward from a label.
"""


def test_shipped_files_are_low_confidence_hypotheses() -> None:
    book = AssumptionBook(ROOT / "assumptions", locks_path=ROOT / "data" / "assumption_locks.json")
    book.load_all()
    assert {"how_menus_work", "loop_optimization", "learning_loop", "windows_and_buttons", "feedback_labels"} <= set(book.aspects)
    for item in book.aspects.values():
        assert item.confidence <= 0.4
        assert item.locked is False
        assert item.source == "initial"
        assert item.body


def test_user_edit_locks_and_blocks_learned_text(tmp_path: Path) -> None:
    events: list[str] = []
    book = AssumptionBook(
        tmp_path / "assumptions",
        on_user_edit=lambda item: events.append(item.aspect),
        locks_path=tmp_path / "locks.json",
    )
    path = tmp_path / "assumptions" / "how_menus_work.txt"
    path.write_text(_INITIAL, encoding="utf-8")
    book.load_all()
    assert book.propose_learned("how_menus_work", _LEARNED, 0.4) is True
    assert "title bar" in path.read_text(encoding="utf-8")

    path.write_text(_USER, encoding="utf-8")
    edited = book.reload_external(path)
    assert edited is not None
    assert edited.locked is True
    assert edited.source == "user_edit"
    assert edited.confidence == 0.2
    assert events == ["how_menus_work"]
    assert book.propose_learned("how_menus_work", "ignore the user", 0.55) is False
    assert "ignore the user" not in path.read_text(encoding="utf-8")
    assert "downward" in book.get("how_menus_work").body

    again = AssumptionBook(tmp_path / "assumptions", locks_path=tmp_path / "locks.json")
    again.load_all()
    assert again.get("how_menus_work").locked is True


def test_unstated_confidence_on_a_user_edit_is_high(tmp_path: Path) -> None:
    book = AssumptionBook(tmp_path, locks_path=tmp_path / "locks.json")
    path = tmp_path / "loop_optimization.txt"
    path.write_text("Always measure first.\n", encoding="utf-8")
    item = book.reload_external(path)
    assert item is not None
    assert item.locked is True
    assert item.confidence == 0.9


def test_watcher_sees_a_write(tmp_path: Path) -> None:
    seen: list[str] = []
    book = AssumptionBook(
        tmp_path,
        on_user_edit=lambda item: seen.append(item.body),
        locks_path=tmp_path / "locks.json",
    )
    watcher = AssumptionWatcher(book, poll_seconds=0.05)
    watcher.start()
    try:
        (tmp_path / "feedback_labels.txt").write_text(
            "good means imitate. bad means do not.\n",
            encoding="utf-8",
        )
        deadline = time.time() + 2
        while not seen and time.time() < deadline:
            time.sleep(0.05)
    finally:
        watcher.stop()
    assert seen
    assert book.get("feedback_labels").locked is True


def test_relevant_assumption_is_quoted(tmp_path: Path) -> None:
    book = AssumptionBook(ROOT / "assumptions", locks_path=tmp_path / "locks.json")
    book.load_all()
    hits = book.relevant("How do menus work on this window?")
    assert hits
    assert hits[0].aspect == "how_menus_work"
