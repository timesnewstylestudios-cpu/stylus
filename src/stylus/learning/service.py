"""Background training bursts so the window does not wait on a step."""

from __future__ import annotations

import threading

from stylus.config import Config
from stylus.learning.trainer import Trainer
from stylus.session import Session


class LearningService:
    def __init__(self, config: Config, session: Session, trainer: Trainer) -> None:
        self.config = config
        self.session = session
        self.trainer = trainer
        trainer.background = True
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="stylus-learn", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.config.train_pause_seconds):
            if self.trainer.pending or self.trainer.buffer.items:
                self.trainer.burst()
                self.trainer.pending = False

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
