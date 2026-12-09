"""Profiles and roofline numbers are measured here, and source files stay put."""

import time
from pathlib import Path

import numpy as np

from stylus.config import load_config
from stylus.optimize.profile import profile_function
from stylus.optimize.report import write_profile_report
from stylus.optimize.roofline import achieved_fraction, measure_limits

_SOURCE = '''def work():
    total = 0
    for i in range(20000):
        total += i
    return total
'''


def test_limits_are_positive_and_named() -> None:
    limits = measure_limits(matmul_n=64, copy_bytes=4 * 1024 * 1024)
    assert limits.peak_gflops > 0
    assert limits.bandwidth_gbs > 0
    assert limits.ridge_flops_per_byte > 0
    text = limits.as_text()
    assert "not an Intel Celeron N4020" in text
    assert limits.host


def test_unspecified_code_is_not_given_a_fake_fraction() -> None:
    limits = measure_limits(matmul_n=32, copy_bytes=1 * 1024 * 1024)
    note = achieved_fraction(limits, 0, 0, 0)
    assert "not applicable" in note


def test_a_counted_gemm_reports_a_fraction_of_the_roof() -> None:
    n = 64
    limits = measure_limits(matmul_n=n, copy_bytes=4 * 1024 * 1024)
    left = np.random.randn(n, n).astype(np.float32)
    right = np.random.randn(n, n).astype(np.float32)

    def run() -> None:
        left @ right

    run()
    start = time.perf_counter()
    run()
    seconds = max(time.perf_counter() - start, 1e-9)
    note = achieved_fraction(limits, 2.0 * n ** 3, seconds, 3.0 * n * n * 4)
    assert "of the roofline" in note
    assert "Not an N4020" in note


def test_profile_report_does_not_edit_the_file(tmp_path: Path) -> None:
    source = tmp_path / "work.py"
    source.write_text(_SOURCE, encoding="utf-8")
    before = source.read_bytes()
    config = load_config(tmp_path / "ws")
    report = write_profile_report(config, source, function="work", timeout=5)
    assert source.read_bytes() == before
    text = report.read_text(encoding="utf-8")
    assert text.startswith("# stylus-output-v1")
    assert "work" in text
    assert "not an Intel Celeron N4020" in text
    assert "not applicable" in text
    assert "was not modified" in text


def test_profile_timeout_leaves_the_file_alone(tmp_path: Path) -> None:
    source = tmp_path / "hang.py"
    source.write_text("def hang():\n    while True:\n        pass\n", encoding="utf-8")
    before = source.read_bytes()
    result = profile_function(source, "hang", timeout=0.4)
    assert source.read_bytes() == before
    assert result.ok is False
    assert "Timed out" in result.text
