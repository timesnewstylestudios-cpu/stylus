"""Paths and resource budgets.

Budgets exist so a later training loop can stay inside a small machine.
The default RAM ceiling is sized for a 4 GB computer that is also running
a desktop, not for this development VM.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Filesystem layout and limits for one Stylus workspace."""

    root: Path
    max_ram_mb: int = 512
    train_burst_seconds: float = 2.0
    train_pause_seconds: float = 1.0
    capture_interval_seconds: float = 8.0
    max_train_batch: int = 4
    max_sequence_length: int = 96
    onnx_detector: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root).expanduser().resolve())

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def assumptions_dir(self) -> Path:
        return self.root / "assumptions"

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def code_dir(self) -> Path:
        return self.outputs_dir / "code"

    @property
    def action_docs_dir(self) -> Path:
        return self.outputs_dir / "docs"

    @property
    def videos_dir(self) -> Path:
        return self.outputs_dir / "videos"

    @property
    def inbox_dir(self) -> Path:
        return self.root / "inbox"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.assumptions_dir,
            self.code_dir,
            self.action_docs_dir,
            self.inbox_dir,
            self.videos_dir / "1_known",
            self.videos_dir / "2_unseen_feasible",
            self.videos_dir / "3_speculative",
            self.videos_dir / "4_self_review",
        ):
            path.mkdir(parents=True, exist_ok=True)


def load_config(root: Path | None = None) -> Config:
    """Resolve the workspace root from an argument, then STYLUS_ROOT, then cwd."""

    if root is None:
        env = os.environ.get("STYLUS_ROOT")
        root = Path(env) if env else Path.cwd()
    ram = os.environ.get("STYLUS_MAX_RAM_MB")
    burst = os.environ.get("STYLUS_TRAIN_BURST_SECONDS")
    interval = os.environ.get("STYLUS_CAPTURE_INTERVAL")
    onnx = os.environ.get("STYLUS_ONNX_DETECTOR")
    config = Config(
        root=root,
        max_ram_mb=int(ram) if ram else 512,
        train_burst_seconds=float(burst) if burst else 2.0,
        capture_interval_seconds=float(interval) if interval else 8.0,
        onnx_detector=Path(onnx) if onnx else None,
    )
    config.ensure_dirs()
    return config
