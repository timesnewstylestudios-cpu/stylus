"""Desktop actions Stylus would take, and does not take."""

from __future__ import annotations

import re
from pathlib import Path

from stylus.config import Config
from stylus.learning.decompose import decompose, render_tree
from stylus.outputs.provenance import write_stamped
from stylus.perception.store import ObservationStore


def write_action_doc(
    config: Config,
    task: str,
    elements: list | None = None,
    ocr_text: str = "",
) -> Path:
    body = render_action_doc(task, elements or [], ocr_text)
    slug = _slug(task)
    return write_stamped(config, f"docs/{slug}.txt", body, kind="action_doc")


def render_action_doc(task: str, elements: list, ocr_text: str) -> str:
    tree = decompose(task)
    lines = [
        "THESE STEPS ARE NOT PERFORMED.",
        "Stylus does not move the pointer, click, or press keys.",
        "",
        f"Task: {task}",
        "",
        "Task tree:",
        render_tree(tree),
        "",
    ]
    if ocr_text.strip():
        lines.append("On-screen text that was actually read:")
        lines.append(ocr_text.strip()[:800])
    else:
        lines.append("No OCR text was supplied for this document.")
    lines.append("")
    lines.append("Detected UI elements (coordinates are pixels of the image that was analyzed):")
    if not elements:
        lines.append("- none supplied")
    for element in elements:
        kind = element["kind"] if isinstance(element, dict) else element.kind
        x = element["x"] if isinstance(element, dict) else element.x
        y = element["y"] if isinstance(element, dict) else element.y
        w = element["w"] if isinstance(element, dict) else element.w
        h = element["h"] if isinstance(element, dict) else element.h
        conf = element["confidence"] if isinstance(element, dict) else element.confidence
        lines.append(f"- {kind} at x={x} y={y} w={w} h={h} confidence={float(conf):.2f}")
        lines.append(
            f"  A person would look at that rectangle before acting on it. Stylus did not."
        )
    lines.append("")
    lines.append("Ordered actions a person would take:")
    number = 1
    for clause in tree.children:
        for step in clause.children:
            lines.append(f"{number}. {step.title} Not performed.")
            number += 1
    if number == 1:
        lines.append("1. Restate the task and look at the screen. Not performed.")
    lines.append("")
    lines.append("None of the actions above were executed.")
    return "\n".join(lines) + "\n"


def latest_observation_text(config: Config) -> tuple[str, list]:
    store = ObservationStore(config)
    rows = store.latest(1)
    if not rows:
        return "", []
    latest = rows[-1]
    return latest.ocr_text, list(latest.elements)


def _slug(task: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", task.lower())[:6]
    base = "_".join(words) or "task"
    return base[:60]
