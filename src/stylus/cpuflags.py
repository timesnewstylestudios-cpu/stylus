"""CPU feature checks used to pick a network backend.

The official PyTorch CPU wheels are built with AVX (this environment reports
AVX-512). An Intel Celeron N4020 does not have AVX. Importing that wheel there
can crash the process, so Stylus checks for AVX before it imports PyTorch and
uses the NumPy network when AVX is absent.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path


def has_avx() -> bool:
    """Return True when this process can execute AVX instructions."""

    forced = _env_flag()
    if forced is not None:
        return forced
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                return "avx" in flags
        return False
    if sys.platform == "win32":
        # PROCESSOR_FEATURE: PF_AVX_INSTRUCTIONS_AVAILABLE = 39
        try:
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(39))
        except (AttributeError, OSError):
            return False
    return False


def _env_flag() -> bool | None:
    import os

    raw = os.environ.get("STYLUS_HAS_AVX", "").strip().lower()
    if raw in {"1", "true", "yes"}:
        return True
    if raw in {"0", "false", "no"}:
        return False
    return None
