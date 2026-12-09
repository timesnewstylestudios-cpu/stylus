"""Turn a recognized output plus a rating into a self-review example."""

from __future__ import annotations

from pathlib import Path

from stylus.config import Config
from stylus.learning.trainer import Trainer
from stylus.provenance.recognize import Match, match_path, reason_about


def review_output(
    trainer: Trainer,
    match: Match,
    rating: str | None,
    why: str,
) -> str:
    text = reason_about(match, rating, why)
    trainer.last_shown = match
    trainer.observe(
        text,
        domain="other",
        kind="self_review",
        priority=4.0,
        rating=rating,
        source_id=match.ident,
    )
    return text


def ingest_shown_path(config: Config, trainer: Trainer, path: Path, rating: str | None = None, why: str = "") -> str | None:
    match = match_path(path, config)
    if match is None:
        return None
    trainer.last_shown = match
    if rating or why:
        return review_output(trainer, match, rating, why)
    return reason_about(match, None, "")
