"""Symbolic task trees.

Every request is split into clauses and then into a fixed checklist for that
domain. The confidence numbers are planner priors from how specific the
wording is. They are not probabilities from the network. The network is not
asked to invent the tree.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_SPLIT = re.compile(r"\s+(?:and then|then|and)\s+|;\s+|\n+", re.IGNORECASE)

TEMPLATES: dict[str, tuple[str, ...]] = {
    "python_opt": (
        "State the success metric (runtime, RAM, or both).",
        "Measure the current code before any rewrite is suggested.",
        "Locate the hottest section from that measurement.",
        "Write a suggested diff under outputs/code. Do not apply it.",
        "Say whether any speedup was measured, or mark it as an estimate.",
    ),
    "ai_ml": (
        "Restate the idea using only the words the user supplied.",
        "Separate what was observed from what is still a guess.",
        "Name a small check this program can run locally on CPU.",
        "Record the belief so the user can edit it later.",
    ),
    "desktop": (
        "Capture the screen and list the UI elements that were actually detected.",
        "Read the on-screen text. If OCR was unavailable, say that.",
        "Order the actions a person would take. Do not perform them.",
        "Write those steps under outputs/docs.",
    ),
    "english": (
        "Keep the user's exact phrasing as the example to learn from.",
        "Wait for a training-field rating before treating a reply as worth imitating.",
        "If no similar example is stored, say that the pattern is not learned yet.",
    ),
    "other": (
        "Define what done looks like.",
        "Split the request into pieces.",
        "List the fact that is missing.",
        "Use on-screen text as evidence, and quote it.",
        "Produce a file only when the request asks for an artifact.",
    ),
}

_DOMAIN_WORDS = {
    "python_opt": ("python", "loop", "optimize", "cython", "faster", "profile", "slow", "runtime"),
    "ai_ml": ("model", "train", "network", "loss", "learning", "neural", "weight"),
    "desktop": ("click", "window", "button", "screen", "menu", "icon", "cursor", "dialog"),
    "english": ("grammar", "sentence", "spell", "phrase", "word", "english"),
}


@dataclass
class GoalNode:
    title: str
    domain: str
    confidence: float
    detail: str = ""
    children: list[GoalNode] = field(default_factory=list)


def classify_domain(text: str) -> str:
    lowered = text.lower()
    scores = {name: 0 for name in _DOMAIN_WORDS}
    for name, words in _DOMAIN_WORDS.items():
        for word in words:
            if word in lowered:
                scores[name] += 1
    best = max(scores, key=lambda name: scores[name])
    if scores[best] == 0:
        return "other"
    return best


def split_clauses(text: str) -> list[str]:
    parts = [part.strip(" .") for part in _SPLIT.split(text.strip())]
    cleaned = [part for part in parts if part]
    return cleaned or [text.strip()]


def planner_confidence(text: str) -> float:
    """A fixed prior. Not a probability the network produced."""

    words = text.split()
    score = 0.34
    if len(words) >= 4:
        score += 0.06
    if any(word.endswith(".py") or "\\" in word or "/" in word for word in words):
        score += 0.05
    if any(word[:1].isdigit() for word in words):
        score += 0.04
    return round(min(score, 0.6), 2)


def decompose(task: str) -> GoalNode:
    clauses = split_clauses(task)
    root = GoalNode(
        title=task.strip(),
        domain=classify_domain(task),
        confidence=planner_confidence(task),
    )
    for clause in clauses:
        domain = classify_domain(clause)
        child = GoalNode(title=clause, domain=domain, confidence=planner_confidence(clause))
        for step in TEMPLATES[domain]:
            child.children.append(
                GoalNode(title=step, domain=domain, confidence=child.confidence, detail="checklist")
            )
        root.children.append(child)
    return root


def render_tree(node: GoalNode) -> str:
    lines: list[str] = []

    def walk(current: GoalNode, prefix: str) -> None:
        lines.append(
            f"{prefix} {current.title}  [{current.domain}, planner confidence {current.confidence:.2f}]"
        )
        for index, child in enumerate(current.children, start=1):
            child_prefix = f"{prefix}.{index}" if prefix else str(index)
            walk(child, child_prefix)

    walk(node, "1")
    return "\n".join(lines)
