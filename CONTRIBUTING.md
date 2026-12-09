# Contributing to Stylus

Stylus is CC0 1.0 Universal. Contributions are dedicated under the same terms: see [`LICENSE`](LICENSE).

## Rules that reviews should enforce

- Honest numbers only. A latency, RAM figure, speedup, or accuracy is either measured on a named machine or labeled as an estimate with the method beside it. Do not present a CI or VM measurement as an Intel Celeron N4020 result.
- Screenshots go in [`docs/screenshots/`](docs/screenshots/). Measurements go in [`docs/measurements/`](docs/measurements/).
- No input injection: no pointer moves, clicks, or synthetic keystrokes for other programs. GUI bindings inside Stylus's own window are allowed.
- No code that edits source. Suggestions are text under `outputs/code/`.
- No hosted LLM API, and no pretrained language-model weights. OCR and UI-detector weights are allowed only when the license is open and a script downloads them. They are not committed.
- The language network stays small enough to train in short CPU bursts under the RAM budget in `stylus.config.Config`.

Full text of the project rules: [`docs/project_rules.md`](docs/project_rules.md).

## Setup

```bash
python -m pip install -e ".[dev]"
pytest
```

Python 3.12+. Tk is in the standard library, but Linux distributions often package it separately (`python3-tk`). The optional compiled extensions are not required for tests:

```bash
python -m pip install -e ".[cython]"
```

The `cython` extra installs setuptools and Cython. Building the extensions, including MSVC Build Tools on Windows, is in [`docs/windows_build.md`](docs/windows_build.md).

## Tests

`pytest` is the suite. Perception tests must not need a real display or a real capture device; they pass images in memory. GUI tests skip themselves when Tk cannot open a window.

CI runs the suite on Ubuntu and Windows, and a separate job builds the Cython extensions once those exist.

## Module table

| Module | Responsibility |
| --- | --- |
| `stylus.cli` | Command-line entry: `gui`, `chat`, `feedback`. |
| `stylus.config` | Workspace paths and CPU / RAM budgets. |
| `stylus.session` | Chat transcript, training feedback, JSONL persistence, responder hook. |
| `stylus.gui` | Tkinter window with a chat log and a separate training field. |
| `stylus.runtime` | Starts background workers. Under pytest, capture stays off. |
| `stylus.safety` | Rejects writes that would leave `outputs/`. |
| `stylus.perception.capture` | Full virtual-screen grab via mss, or a still image in tests. |
| `stylus.perception.ocr` | Tesseract OCR. Missing binary becomes an explicit empty result. |
| `stylus.perception.detect` | Geometric UI rectangles, plus an optional ONNX box model. |
| `stylus.perception.store` | Timestamped observation JSONL and a compact JPEG. |
| `stylus.perception.pipeline` | One grab, read, detect, and store cycle. |
| `stylus.perception.service` | Periodic capture thread. Failures stay on the status line. |
| `stylus.cpuflags` | AVX check. Chooses PyTorch or NumPy before importing PyTorch. |
| `stylus.learning.tokenize` | Byte tokenizer and domain / rating markers. |
| `stylus.learning.model` | PyTorch GRU, 326,865 parameters, random init. |
| `stylus.learning.model_numpy` | Same network and a hand-written training step for CPUs without AVX. |
| `stylus.persist` | Atomic replace so a crash cannot leave a half-written file. |
| `stylus.arc.tasks` | ARC-AGI-1/2 JSON grids. No network. |
| `stylus.arc.dsl` | Grid transforms. Short programs are tried first. |
| `stylus.arc.search` | Two attempts per test input. The ranker only breaks ties. |
| `stylus.arc.score` | Exact-match mean over test outputs. |
| `stylus.arc.toolkit` | Optional MIT `arc-agi` package. Does not call the hosted API. |
| `stylus.arc.submit` | Writes `submission.json` with two attempts. Does not upload it. |
| `stylus.learning.replay` | Fixed buffer on disk. Recent half is kept; older items drop by lowest priority. |
| `stylus.learning.decompose` | Symbolic task tree. Confidence is a planner prior. |
| `stylus.learning.trainer` | Short online bursts, RAM ceiling, checkpoints under `data/`. |
| `stylus.learning.respond` | Chat reply: the tree, then a sample only after the loss threshold. |
| `stylus.learning.ingest` | OCR text becomes an example. `self_output` observations do not. |
| `stylus.learning.service` | Background bursts so the window does not wait on a step. |
| `stylus.assumptions.book` | Parse assumption files. User edits lock an aspect. |
| `stylus.assumptions.watcher` | Poll the directory and reload. Own writes are not user edits. |
| `stylus.outputs.provenance` | Header and registry row for every text file Stylus writes. |
| `stylus.outputs.suggest` | Read-only code suggestion. String-concat loops get a harness timing. |
| `stylus.outputs.actions` | Desktop steps that are explicitly not performed. |
| `stylus.outputs.dispatch` | Chat hook that writes those files and names the paths. |
| `stylus.outputs.video` | Four mp4 categories. Imagined frames carry a red banner. |
| `stylus.provenance.mark` | 4×4 block watermark. Checked after the mp4 encode. |
| `stylus.provenance.recognize` | Header, watermark, and registry. A match is not new outside text. |
| `stylus.provenance.review` | Rating plus a recognized output becomes a self-review example. |
| `stylus.optimize.roofline` | GEMM peak and copy bandwidth measured on this host. |
| `stylus.optimize.profile` | cProfile in a subprocess with a timeout. |
| `stylus.optimize.report` | Writes the profile, the limits, and a pointer at the suggestion. |
| `stylus.native` | Picks Cython or the pure Python hot paths. |
| `stylus.pure.*` | Python implementations of stats, sampling, and bar blend. |
| `stylus.cython.*` | Matching Cython sources, built by `setup.py`. |

## Reviews

Prefer a small, testable change that states what it does not do. If you add a measurement, commit the command output under `docs/measurements/` and name the CPU it ran on.
