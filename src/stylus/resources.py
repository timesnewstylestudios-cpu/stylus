"""Process memory, read the same way on Linux and Windows.

Figures from this helper are the resident set of this process on the machine
that is running it. They are not a measurement of an Intel Celeron N4020
unless that is the machine.
"""

from __future__ import annotations

import ctypes
import platform
import sys
from pathlib import Path


def rss_mb() -> float | None:
    """Resident set size in mebibytes, or None if this OS does not report it."""

    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                # Value is in kilobytes.
                return int(line.split()[1]) / 1024.0
        return None
    if sys.platform == "win32":
        return _windows_rss_mb()
    return None


def host_summary() -> str:
    cpu = _cpu_model() or platform.processor() or "unknown cpu"
    return f"{platform.platform()} | {cpu}"


def _cpu_model() -> str:
    info = Path("/proc/cpuinfo")
    if not info.is_file():
        return ""
    for line in info.read_text(encoding="utf-8").splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    return ""


def _windows_rss_mb() -> float | None:
    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    process = ctypes.windll.kernel32.GetCurrentProcess()
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        process,
        ctypes.byref(counters),
        counters.cb,
    )
    if not ok:
        return None
    return counters.WorkingSetSize / (1024.0 * 1024.0)
