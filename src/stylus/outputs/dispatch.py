"""Decide which text files a chat message should produce."""

from __future__ import annotations

from pathlib import Path

from stylus.config import Config
from stylus.outputs.actions import latest_observation_text, write_action_doc
from stylus.outputs.suggest import suggest_file

_DESKTOP = ("click", "menu", "button", "screen", "window", "icon", "dialog")


def produce(config: Config, user_text: str) -> str:
    """Write suggestion and action files. Returns a short note for the reply."""

    notes: list[str] = []
    for token in user_text.replace(",", " ").split():
        cleaned = token.strip("`\"'")
        if not cleaned.endswith(".py"):
            continue
        path = Path(cleaned)
        if not path.is_file():
            notes.append(f"No suggestion written for {cleaned}: that file is not in the working directory.")
            continue
        before = path.read_bytes()
        suggestion = suggest_file(config, path)
        after = path.read_bytes()
        if before != after:
            raise RuntimeError(f"suggestion writer modified {path}")
        speed = (
            f"harness measured {suggestion.measured_speedup:.2f}x"
            if suggestion.measured_speedup is not None
            else "speedup not measured"
        )
        notes.append(f"Wrote suggestion {suggestion.path} ({speed}). The source file was not modified.")
    if any(word in user_text.lower() for word in _DESKTOP):
        ocr_text, elements = latest_observation_text(config)
        doc = write_action_doc(config, user_text, elements, ocr_text)
        notes.append(f"Wrote action document {doc}. The actions were not performed.")
    return "\n".join(notes)
