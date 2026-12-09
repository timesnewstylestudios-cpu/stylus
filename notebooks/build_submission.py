"""Build an ARC-AGI-2 submission.json on this machine. Does not upload it.

Kaggle's evaluation notebooks have no internet. Run this the same way there:
point it at the task JSON directory that was attached as a dataset, and write
the file into the notebook's working directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python notebooks/build_submission.py` from a source checkout.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stylus.arc.submit import write_submission  # noqa: E402
from stylus.arc.tasks import load_tasks  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write submission.json. Does not submit it.")
    parser.add_argument("--tasks", type=Path, required=True, help="Directory of ARC-AGI JSON tasks.")
    parser.add_argument("--output", type=Path, default=Path("submission.json"))
    parser.add_argument("--seconds", type=float, default=0.5)
    args = parser.parse_args(argv)
    tasks = load_tasks(args.tasks)
    if not tasks:
        print(f"no JSON tasks in {args.tasks}", file=sys.stderr)
        return 2
    payload = write_submission(tasks, args.output, seconds_per_task=args.seconds)
    outputs = sum(len(rows) for rows in payload.values())
    print(f"wrote {args.output} tasks={len(payload)} test_inputs={outputs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
