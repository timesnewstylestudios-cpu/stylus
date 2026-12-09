"""Background workers started with the desktop window.

Later parts of Stylus (capture, learning, file watching) attach themselves
here. A worker that is not installed yet is skipped. A worker that is
installed and fails to import is not hidden.
"""

from __future__ import annotations

import importlib.util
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
    """Start whatever background workers this installation includes."""

    del config, session
    return []
