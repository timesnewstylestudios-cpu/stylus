"""Guards that keep Stylus an observer and a writer of suggestion files.

Stylus never synthesizes operating-system input. Key bindings inside its own
window are ordinary GUI events, not input injection. This module only checks
that files it writes stay under the workspace ``outputs`` directory.
"""

from __future__ import annotations

from pathlib import Path


class OutputPathError(ValueError):
    """Raised when a write would leave the outputs directory."""


def assert_under_outputs(root: Path, path: Path) -> Path:
    """Return ``path`` resolved, or raise if it is not inside ``root/outputs``."""

    outputs = (Path(root).resolve() / "outputs").resolve()
    resolved = Path(path).resolve()
    if resolved != outputs and outputs not in resolved.parents:
        raise OutputPathError(f"{resolved} is outside {outputs}")
    return resolved
