"""Turn an observation into a training example, unless it is our own output.

Self-output is not world text. Recognition of that case is filled in later;
the flag on the observation is already honored.
"""

from __future__ import annotations

from stylus.learning.decompose import classify_domain
from stylus.learning.trainer import Trainer


def ingest_observation(trainer: Trainer, observation) -> bool:
    if getattr(observation, "self_output", False):
        return False
    text = str(getattr(observation, "ocr_text", "") or "").strip()
    if len(text) < 3:
        return False
    trainer.observe(
        text,
        domain=classify_domain(text),
        kind="ocr",
        priority=0.4,
        source_id=str(getattr(observation, "id", "")),
    )
    return True
