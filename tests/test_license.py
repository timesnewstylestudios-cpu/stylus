"""The dedication is CC0, stated in the license file, the README, and pyproject."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_license_is_cc0_full_text() -> None:
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    for phrase in (
        "CC0 1.0 Universal",
        "Statement of Purpose",
        "Copyright and Related Rights",
        "2. Waiver.",
        "3. Public License Fallback.",
        "4. Limitations and Disclaimers.",
        "non transferable, non sublicensable, non exclusive",
        "the present or absence of errors",
    ):
        assert phrase in text


def test_readme_and_pyproject_state_cc0() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "CC0 1.0 Universal" in readme
    assert 'license = "CC0-1.0"' in project
