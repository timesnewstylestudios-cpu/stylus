"""Background workers started with the desktop window.

Later parts of Stylus (capture, learning, file watching) attach themselves
here. A worker that is not installed yet is skipped. A worker that is
installed and fails to import is not hidden.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Protocol

from stylus.config import Config
from stylus.session import Session


class Service(Protocol):
    def stop(self) -> None:
        """Stop the worker. Must be safe to call more than once."""


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def start_services(config: Config, session: Session) -> list[Service]:
    """Start whatever background workers this installation includes.

    Tests set ``PYTEST_CURRENT_TEST``. Capture is not started then, so a
    widget test does not grab a display. ``STYLUS_NO_CAPTURE=1`` does the
    same for a manual run.
    """

    if os.environ.get("STYLUS_NO_CAPTURE") == "1":
        return []
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return []
    services: list[Service] = []
    trainer = getattr(session.responder, "trainer", None)
    if trainer is not None and module_available("stylus.learning.service"):
        from stylus.learning.service import LearningService

        learning = LearningService(config, session, trainer)
        learning.start()
        services.append(learning)
    if module_available("stylus.perception.service"):
        from stylus.perception.service import CaptureService

        sink = None
        if trainer is not None and module_available("stylus.learning.ingest"):
            from stylus.learning.ingest import ingest_observation

            def sink(observation, trainer=trainer):
                if observation.self_output:
                    from stylus.provenance.recognize import match_text

                    trainer.last_shown = match_text(observation.ocr_text, config)
                    return
                ingest_observation(trainer, observation)

        capture = CaptureService(config, session, on_observation=sink)
        capture.start()
        services.append(capture)
    if module_available("stylus.assumptions.watcher"):
        from stylus.assumptions.book import AssumptionBook
        from stylus.assumptions.watcher import AssumptionWatcher

        book = AssumptionBook(config.assumptions_dir, locks_path=config.data_dir / "assumption_locks.json")

        def on_edit(assumption, trainer=trainer):
            if trainer is None:
                return
            from stylus.learning.decompose import classify_domain

            trainer.observe(
                assumption.body,
                domain=classify_domain(assumption.body + " " + assumption.aspect),
                kind="assumption",
                priority=5.0,
                source_id=assumption.aspect,
            )
            trainer.request_burst()

        book.on_user_edit = on_edit
        watcher = AssumptionWatcher(book)
        watcher.start()
        services.append(watcher)
    return services
