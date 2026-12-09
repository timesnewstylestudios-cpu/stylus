"""Suggestions and action documents are text files. Source is not edited."""

import ast
from pathlib import Path

from stylus.cli import main
from stylus.config import load_config
from stylus.outputs.actions import render_action_doc
from stylus.outputs.suggest import measure_concat_harness, rewrite_source, suggest_file

_SOURCE = '''def build(parts):
    out = ""
    for part in parts:
        out = out + part
    return out
'''


def test_suggestion_does_not_touch_the_source(tmp_path: Path) -> None:
    source = tmp_path / "build.py"
    source.write_text(_SOURCE, encoding="utf-8")
    before = source.read_bytes()
    config = load_config(tmp_path / "ws")
    written = suggest_file(config, source)
    assert source.read_bytes() == before
    text = written.path.read_text(encoding="utf-8")
    assert text.startswith("# stylus-output-v1")
    assert "not applied" in text
    assert "Measured speedup:" in text
    assert "not an N4020" in text
    assert written.path.is_relative_to(config.outputs_dir)
    assert not list(source.parent.glob("*.suggestion.txt"))
    proposed, reasons, rewrote = rewrite_source(_SOURCE)
    assert rewrote is True
    assert proposed is not None
    ast.parse(proposed)
    assert "join" in proposed
    assert any("join" in reason or "collecting" in reason for reason in reasons)


def test_no_pattern_says_speedup_was_not_measured() -> None:
    proposed, reasons, rewrote = rewrite_source("def ready(value):\n    return value\n")
    assert proposed is None
    assert rewrote is False
    assert any("not measured" in reason for reason in reasons)


def test_harness_join_is_not_slower_on_this_host() -> None:
    ratio = measure_concat_harness()
    # On CPython 3.12 the in-place resize keeps this near 1.3x on the dev VM.
    # The assertion is only that join did not lose. The file reports the ratio.
    assert ratio > 1.0


def test_action_doc_says_the_steps_are_not_performed() -> None:
    body = render_action_doc(
        "open the export menu",
        [{"kind": "button", "x": 10, "y": 20, "w": 80, "h": 24, "confidence": 0.8}],
        "Export",
    )
    assert "NOT PERFORMED" in body
    assert "does not move the pointer" in body
    assert "x=10" in body
    assert "Export" in body
    assert "None of the actions above were executed." in body


def test_cli_suggest_and_document(tmp_path: Path, capsys) -> None:
    source = tmp_path / "build.py"
    source.write_text(_SOURCE, encoding="utf-8")
    code = main(["--root", str(tmp_path), "suggest", str(source)])
    assert code == 0
    printed = capsys.readouterr().out.strip()
    assert Path(printed).is_file()
    assert source.read_text(encoding="utf-8") == _SOURCE
    code = main(["--root", str(tmp_path), "document", "open the export menu"])
    assert code == 0
    doc = Path(capsys.readouterr().out.strip())
    assert "NOT PERFORMED" in doc.read_text(encoding="utf-8")
