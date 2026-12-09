"""Workspace paths are created and can be pointed at a temporary root."""

from pathlib import Path

from stylus.config import load_config
from stylus.runtime import module_available, start_services
from stylus.session import Session


def test_layout_and_idle_runtime(tmp_path: Path) -> None:
    config = load_config(tmp_path)
    assert config.max_ram_mb == 512
    assert (tmp_path / "outputs" / "videos" / "4_self_review").is_dir()
    assert (tmp_path / "assumptions").is_dir()
    assert module_available("stylus.session")
    assert module_available("stylus.learning.respond")
    session = Session(config)
    # pytest sets PYTEST_CURRENT_TEST, so the window's background workers stay off.
    assert start_services(config, session) == []
