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

The `cython` extra installs setuptools and Cython. Building the extensions is documented with the extension code, including MSVC Build Tools on Windows.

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

## Reviews

Prefer a small, testable change that states what it does not do. If you add a measurement, commit the command output under `docs/measurements/` and name the CPU it ran on.
