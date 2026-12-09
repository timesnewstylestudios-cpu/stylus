"""Time the pure Python hot paths against Cython, when the extensions are built.

Writes docs/measurements/cython_bench.json. The numbers are for this host,
not an Intel Celeron N4020, unless you run the script there.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from stylus.pure import composite as py_composite
from stylus.pure import features as py_features
from stylus.pure import replay_sample as py_replay
from stylus.resources import host_summary


def _best(fn, repeats: int = 5) -> float:
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return min(samples)


def _maybe_cython():
    try:
        from stylus import _cy_composite, _cy_features, _cy_replay
    except ImportError:
        return None
    return _cy_features, _cy_replay, _cy_composite


def main() -> int:
    gray = np.random.randint(0, 255, size=(720, 1280), dtype=np.uint8)
    priorities = np.random.random(4000)
    rgb = np.random.randint(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    cython = _maybe_cython()
    rows = {
        "host": host_summary(),
        "not_the_target_machine": True,
        "cython_built": cython is not None,
        "image_stats_python_ms": round(_best(lambda: py_features.image_stats(gray)) * 1000, 3),
        "sample_python_ms": round(_best(lambda: py_replay.sample_indices(priorities, 1000, 1)) * 1000, 3),
        "blend_python_ms": round(
            _best(lambda: py_composite.blend_bar(rgb.copy(), 680, 720, 0, 0, 0, 0.15)) * 1000, 3
        ),
    }
    if cython is not None:
        features, replay, composite = cython
        rows["image_stats_cython_ms"] = round(_best(lambda: features.image_stats(gray)) * 1000, 3)
        rows["sample_cython_ms"] = round(_best(lambda: replay.sample_indices(priorities, 1000, 1)) * 1000, 3)
        rows["blend_cython_ms"] = round(
            _best(lambda: composite.blend_bar(rgb.copy(), 680, 720, 0, 0, 0, 0.15)) * 1000, 3
        )
        rows["image_stats_speedup"] = round(rows["image_stats_python_ms"] / rows["image_stats_cython_ms"], 2)
        rows["sample_speedup"] = round(rows["sample_python_ms"] / rows["sample_cython_ms"], 2)
        rows["blend_speedup"] = round(rows["blend_python_ms"] / rows["blend_cython_ms"], 2)
    path = Path("docs/measurements/cython_bench.json")
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
