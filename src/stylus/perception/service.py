"""Background full-screen capture on a timer.

The first grab happens on this thread, not on the GUI thread. Failures are
stored as status text. They do not synthesize input and they do not crash
the window.
"""

from __future__ import annotations

import threading

from stylus.config import Config
from stylus.perception.pipeline import PerceptionPipeline
from stylus.session import Session


class CaptureService:
    def __init__(
        self,
        config: Config,
        session: Session,
        pipeline: PerceptionPipeline | None = None,
        on_observation=None,
    ) -> None:
        self.config = config
        self.session = session
        self.pipeline = pipeline if pipeline is not None else PerceptionPipeline(config)
        self.on_observation = on_observation
        self.interval = config.capture_interval_seconds
        self.seen = 0
        self.last_id = ""
        self.last_error = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        session.status_provider = self.status

    def status(self) -> str:
        if self.last_error:
            return f"capture error: {self.last_error}"
        if self.seen:
            return f"observations: {self.seen}"
        return "capture: waiting"

    def once(self):
        try:
            observation = self.pipeline.once()
        except Exception as exc:
            self.last_error = str(exc)
            return None
        self.last_error = ""
        self.seen += 1
        self.last_id = observation.id
        if self.on_observation is not None:
            self.on_observation(observation)
        return observation

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="stylus-capture", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        self.once()
        while not self._stop.wait(self.interval):
            self.once()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
