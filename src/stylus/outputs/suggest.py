"""Suggest a Python rewrite. The source file is only read.

The one rewrite this module applies in the suggestion text is a loop that
builds a string with ``+`` after ``name = ""``. The diff is unparsed Python,
so formatting can change; it is still only a suggestion. A speedup figure is
measured on a small harness of that pattern on this machine, not on the
user's whole program, and it is not an N4020 number.
"""

from __future__ import annotations

import ast
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path

from stylus.config import Config
from stylus.outputs.provenance import write_stamped


@dataclass
class Suggestion:
    path: Path
    rewrote: bool
    reasons: list[str]
    measured_speedup: float | None


def suggest_file(config: Config, source_path: Path) -> Suggestion:
    source_path = Path(source_path)
    original = source_path.read_text(encoding="utf-8")
    proposed, reasons, rewrote = rewrite_source(original)
    measured = measure_concat_harness() if rewrote else None
    body = _render(source_path, original, proposed, reasons, measured)
    relative = f"code/{source_path.stem}.suggestion.txt"
    written = write_stamped(config, relative, body, kind="code_suggestion")
    return Suggestion(path=written, rewrote=rewrote, reasons=reasons, measured_speedup=measured)


def rewrite_source(source: str) -> tuple[str | None, list[str], bool]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return None, [f"Could not parse the file ({exc.msg}). No rewrite suggested."], False
    reasons = _static_notes(tree)
    changed = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and _rewrite_function(node):
            changed = True
            reasons.insert(0, "A loop appends to a string that started as \"\". Suggested collecting pieces and joining once.")
    if not changed:
        if not reasons:
            reasons.append("No string-concat loop or range(len) loop stood out. No rewrite suggested.")
        reasons.append("Speedup: not measured, because no rewritten snippet was produced.")
        return None, reasons, False
    return ast.unparse(tree) + "\n", reasons, True


def measure_concat_harness(rounds: int = 4, count: int = 8000) -> float:
    """Return fast/slow as a ratio greater than 1 when join wins.

    Measured on a harness, on this host, in this process. Not the user's file
    and not an Intel Celeron N4020 unless this process is running on one.
    """

    def slow() -> str:
        text = ""
        piece = "a"
        for _ in range(count):
            text = text + piece
        return text

    def fast() -> str:
        parts = []
        piece = "a"
        for _ in range(count):
            parts.append(piece)
        return "".join(parts)

    slow()
    fast()
    slow_s = _best(slow, rounds)
    fast_s = _best(fast, rounds)
    if fast_s <= 0:
        return 1.0
    return slow_s / fast_s


def _best(fn, rounds: int) -> float:
    samples = []
    for _ in range(rounds):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return min(samples)


def _rewrite_function(fn: ast.FunctionDef) -> bool:
    empties = {
        stmt.targets[0].id
        for stmt in fn.body
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value == ""
    }
    if not empties:
        return False
    used: set[str] = set()
    new_body: list[ast.stmt] = []
    changed = False
    for stmt in fn.body:
        if isinstance(stmt, ast.For):
            name = _loop_concat_name(stmt, empties)
            if name is not None:
                used.add(name)
                new_body.append(_rewrite_loop(stmt, name))
                new_body.append(_join_assign(name))
                changed = True
                continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id in empties and stmt.targets[0].id in _future_use(fn, empties):
                # Replaced later, when we know the loop uses it. Keep for now
                # and swap if that name ends up in ``used`` — handled below.
                pass
        new_body.append(stmt)
    if not changed:
        return False
    swapped: list[ast.stmt] = []
    for stmt in new_body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id in used
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value == ""
        ):
            swapped.append(ast.parse(f"{stmt.targets[0].id}_parts = []").body[0])
        else:
            swapped.append(stmt)
    fn.body = swapped
    return True


def _future_use(fn: ast.FunctionDef, names: set[str]) -> set[str]:
    found = set()
    for stmt in fn.body:
        if isinstance(stmt, ast.For) and _loop_concat_name(stmt, names):
            found.add(_loop_concat_name(stmt, names))
    return {name for name in found if name}


def _loop_concat_name(loop: ast.For, names: set[str]) -> str | None:
    for stmt in loop.body:
        name = _concat_name(stmt, names)
        if name:
            return name
    return None


def _concat_name(stmt: ast.stmt, names: set[str]) -> str | None:
    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) and isinstance(stmt.op, ast.Add):
        if stmt.target.id in names:
            return stmt.target.id
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.BinOp)
        and isinstance(stmt.value.op, ast.Add)
        and isinstance(stmt.value.left, ast.Name)
    ):
        name = stmt.targets[0].id
        if name in names and stmt.value.left.id == name:
            return name
    return None


def _rewrite_loop(loop: ast.For, name: str) -> ast.For:
    body: list[ast.stmt] = []
    replaced = False
    for stmt in loop.body:
        if not replaced and _concat_name(stmt, {name}) == name:
            value = stmt.value if isinstance(stmt, ast.AugAssign) else stmt.value.right
            call = ast.Expr(
                value=ast.Call(
                    func=ast.Attribute(value=ast.Name(id=f"{name}_parts", ctx=ast.Load()), attr="append", ctx=ast.Load()),
                    args=[value],
                    keywords=[],
                )
            )
            body.append(call)
            replaced = True
        else:
            body.append(stmt)
    loop.body = body
    return loop


def _join_assign(name: str) -> ast.stmt:
    return ast.parse(f'{name} = "".join({name}_parts)').body[0]


def _static_notes(tree: ast.AST) -> list[str]:
    notes = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.For) or not isinstance(node.iter, ast.Call):
            continue
        func = node.iter.func
        if not isinstance(func, ast.Name) or func.id != "range" or not node.iter.args:
            continue
        inner = node.iter.args[0]
        if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id == "len":
            notes.append(
                "A loop is written as range(len(...)). If the index is only used to read the sequence, iterating the items avoids the index. Speedup: not measured."
            )
            break
    return notes


def _render(source_path: Path, original: str, proposed: str | None, reasons: list[str], measured: float | None) -> str:
    lines = [
        f"Suggestion for {source_path.name}. This diff is not applied.",
        "",
        "Reasoning:",
    ]
    lines.extend(f"- {reason}" for reason in reasons)
    lines.append("")
    if measured is None:
        lines.append("Measured speedup: none. No harness was run.")
    else:
        lines.append(
            "Measured speedup: "
            f"{measured:.2f}x on a harness that concatenates a one-character string "
            "8000 times versus joining a list, best of 4, in this process. "
            "This is not a timing of the file above and not an N4020 result. "
            "CPython can resize an unshared string in place, so this ratio can sit "
            "near 1. The number above is the measurement, not a textbook estimate."
        )
    lines.append("")
    if proposed is None:
        lines.append("No diff. The file was not rewritten in the suggestion.")
        return "\n".join(lines) + "\n"
    import difflib

    diff = "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            proposed.splitlines(keepends=True),
            fromfile=str(source_path),
            tofile=str(source_path) + " (suggestion, not applied)",
        )
    )
    lines.append("Diff (not applied):")
    lines.append(diff if diff.endswith("\n") else diff + "\n")
    lines.append("Unparsed suggestion follows, still not applied:")
    lines.append(textwrap.indent(proposed, ""))
    return "\n".join(lines)
