"""Run a no-argument function under cProfile in a subprocess.

The subprocess is the timeout boundary. Stylus does not edit the file it profiles.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProfileResult:
    function: str
    ok: bool
    text: str


def no_arg_functions(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    names = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        required = len(node.args.args) - len(node.args.defaults)
        if required == 0 and not node.args.kwonlyargs:
            names.append(node.name)
    return names


def profile_function(path: Path, function: str, timeout: float = 5.0) -> ProfileResult:
    script = textwrap.dedent(
        f"""
        import cProfile
        import importlib.util
        import io
        import pstats
        spec = importlib.util.spec_from_file_location("stylus_user_profile", {str(path)!r})
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fn = getattr(module, {function!r})
        profiler = cProfile.Profile()
        profiler.enable()
        fn()
        profiler.disable()
        buffer = io.StringIO()
        pstats.Stats(profiler, stream=buffer).sort_stats("cumulative").print_stats(15)
        print(buffer.getvalue())
        """
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return ProfileResult(function, False, f"Timed out after {timeout:.1f}s. The function was not modified.")
    if completed.returncode != 0:
        err = (completed.stderr or completed.stdout or "profiler failed").strip()
        return ProfileResult(function, False, err[-2000:])
    return ProfileResult(function, True, completed.stdout[-4000:])
