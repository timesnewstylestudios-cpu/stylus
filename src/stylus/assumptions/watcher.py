"""Reload assumption files when they change on disk.

The poll is 0.2 seconds by default. That is the reload latency, not a cache
the user has to flush. A write Stylus itself just made is recognized by hash
and is not treated as a user edit.
"""

from __future__ import annotations

import threading
from pathlib import Path

from stylus.assumptions.book import AssumptionBook


class AssumptionWatcher:
    def __init__(self, book: AssumptionBook, poll_seconds: float = 0.2) -> None:
        self.book = book
        self.poll_seconds = poll_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seen: dict[Path, tuple[int, int]] = {}

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.book.load_all()
        self._seen = self._snapshot()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="stylus-assumptions", daemon=True)
        self._thread.start()

    def poll_once(self) -> None:
        current = self._snapshot()
        for path, marker in current.items():
            if self._seen.get(path) != marker:
                self.book.reload_external(path)
        self._seen = current

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            self.poll_once()

    def _snapshot(self) -> dict[Path, tuple[int, int]]:
        found: dict[Path, tuple[int, int]] = {}
        for path in self.book.directory.glob("*.txt"):
            stat = path.stat()
            found[path.resolve()] = (stat.st_mtime_ns, stat.st_size)
        return found
