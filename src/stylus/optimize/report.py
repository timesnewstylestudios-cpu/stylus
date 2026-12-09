"""One suggestion file: profile, machine limits, and a diff that is not applied."""

from __future__ import annotations

from pathlib import Path

from stylus.config import Config
from stylus.optimize.profile import no_arg_functions, profile_function
from stylus.optimize.roofline import achieved_fraction, measure_limits
from stylus.outputs.provenance import write_stamped
from stylus.outputs.suggest import rewrite_source, suggest_file


def write_profile_report(
    config: Config,
    source_path: Path,
    function: str | None = None,
    timeout: float = 5.0,
) -> Path:
    source_path = Path(source_path)
    before = source_path.read_bytes()
    source = before.decode("utf-8")
    names = no_arg_functions(source)
    chosen = function or (names[0] if names else "")
    if function and function not in names:
        profile = f"{function} has required arguments or is not a top-level function. It was not called."
    elif not chosen:
        profile = "No top-level function with zero required arguments. Nothing was executed."
    else:
        result = profile_function(source_path, chosen, timeout=timeout)
        profile = result.text if result.ok else result.text
    if source_path.read_bytes() != before:
        raise RuntimeError(f"profiler changed {source_path}")
    limits = measure_limits(matmul_n=128, copy_bytes=8 * 1024 * 1024)
    _proposed, reasons, rewrote = rewrite_source(source)
    suggestion = suggest_file(config, source_path)
    if source_path.read_bytes() != before:
        raise RuntimeError(f"suggestion writer changed {source_path}")
    roofline = achieved_fraction(limits, 0, 0, 0)
    body = "\n".join(
        [
            f"Profile of {source_path.name}. The file was not modified.",
            "",
            "Machine limits (measured in this process):",
            limits.as_text().rstrip(),
            "",
            roofline,
            "",
            "Profile:",
            profile.rstrip() or "(empty)",
            "",
            "Static notes:",
            *[f"- {reason}" for reason in reasons],
            "",
            f"A separate suggestion file was written at {suggestion.path}.",
            "Rewritten: " + ("yes, see that file" if rewrote else "no"),
            "Any speedup stated there is either a harness measurement or explicitly not measured.",
            "",
        ]
    )
    return write_stamped(config, f"code/{source_path.stem}.profile.txt", body, kind="profile_report")
