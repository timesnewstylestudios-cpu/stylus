"""Stylus stays an observer: no input-injection APIs, writes stay in outputs/."""

from pathlib import Path

import pytest

from stylus.safety import OutputPathError, assert_under_outputs

ROOT = Path(__file__).resolve().parents[1]

# Tokens that mean "drive the pointer or the keyboard of the desktop".
# Kept in the test, not in product source, so the scan cannot match itself.
_FORBIDDEN = (
    "pyautogui",
    "pynput",
    "mouse_event",
    "keybd_event",
    "sendinput",
    "setcursorpos",
    "pywinauto",
    "xdotool",
    "nircmd",
    "api.openai.com",
    "api.anthropic.com",
    "api-inference.huggingface.co",
    "generativelanguage.googleapis.com",
)


def test_product_source_has_no_input_injection() -> None:
    src = ROOT / "src"
    offenders: list[str] = []
    for path in src.rglob("*.py"):
        lowered = path.read_text(encoding="utf-8").lower()
        for token in _FORBIDDEN:
            if token in lowered:
                offenders.append(f"{path.relative_to(ROOT)} contains {token}")
    assert offenders == []


def test_output_guard_rejects_source_and_accepts_outputs(tmp_path: Path) -> None:
    outside = tmp_path / "src" / "stylus" / "gui.py"
    outside.parent.mkdir(parents=True)
    outside.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(OutputPathError):
        assert_under_outputs(tmp_path, outside)

    allowed = tmp_path / "outputs" / "code" / "idea.txt"
    allowed.parent.mkdir(parents=True)
    assert assert_under_outputs(tmp_path, allowed) == allowed.resolve()


def test_output_guard_rejects_dotdot_escape(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    escaped = tmp_path / "outputs" / "code" / ".." / ".." / "secrets.txt"
    with pytest.raises(OutputPathError):
        assert_under_outputs(tmp_path, escaped)
