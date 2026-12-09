# Stylus

Stylus is a desktop assistant that watches the screen, reads what you type to it, and learns only from that. It writes suggestions. It does not act on them.

**License: [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/legalcode).** The full legal text is in [`LICENSE`](LICENSE). You can copy, modify, and redistribute this project for any purpose, including commercial use, without asking permission.

Stylus is a CPU-only program. It does not call OpenAI, Anthropic, Hugging Face, or any other hosted model API, and it does not download a language-model checkpoint. The language network, once this build includes it, starts from small random weights and is trained on chats, training-field feedback, on-screen text, and assumption files you edit.

## What it will not do

- It will not move the pointer, click, or press keys. There is no input-injection code.
- It will not edit its own source or yours. Code ideas are text files under `outputs/code/`. You apply them yourself, if you want to.
- It will not pretend a randomly initialized network is a fluent chatbot. Early replies are records, task trees, and explicit statements of what has not been learned yet.

## Target machine

The machine this is sized for is a laptop with an Intel Celeron N4020 (2 cores, 1.1 GHz base, no AVX) and 4 GB of RAM, running Windows. Default training bursts are short and stop around a 512 MB RAM budget for the process, leaving the rest of the 4 GB for Windows and the browser.

Numbers published in `docs/measurements/` are measured on the computer that produced them. A figure from CI or from a development VM is not an N4020 measurement, and the write-up says so.

## Run

Python 3.12 or newer.

```bash
python -m pip install -e ".[dev]"
stylus gui
```

Headless equivalents, used by tests and by scripts:

```bash
stylus chat "How would I speed up this loop?"
stylus feedback --rating "less good" --why "You restated the question and stopped."
```

`--root` sets the workspace directory. The default is the current directory, or `STYLUS_ROOT` if that variable is set. Chat and feedback are appended to `data/chat.jsonl` and `data/feedback.jsonl`. The replay buffer is `data/replay.jsonl`. Trainer counters and the random-number state are `data/trainer_state.json`. Weights are `data/model.npz` (NumPy) or `data/model.pt` (PyTorch). Each of those files is replaced atomically, so a crash mid-write keeps the previous complete file. The window status line shows the workspace root, which is `STYLUS_ROOT` or the current directory. Closing the window saves the weights even when no training burst has just finished.

![Chat window and the separate training field](docs/screenshots/gui_chat_training.png)

The window has two separate writing areas:

1. **Chat**, for tasks and questions.
2. **Training feedback**, for a rating (`good`, `less good`, or `bad`) and the reason. That field is supervision. It is not another chat message.

## Layout

| Path | What it is |
| --- | --- |
| `assumptions/` | One plain-text belief file per topic. Your edits override learned text. |
| `outputs/code/` | Suggested diffs and rewrites. Never applied by Stylus. |
| `outputs/docs/` | Step-by-step desktop actions Stylus would take, and does not take. |
| `outputs/videos/1_known/` | Short videos of tasks it has evidence for. |
| `outputs/videos/2_unseen_feasible/` | Tasks it has not seen, but whose pieces look available. |
| `outputs/videos/3_speculative/` | Low-confidence illustrations. |
| `outputs/videos/4_self_review/` | What it thinks it should improve, and why. |
| `docs/screenshots/` | Pictures of the window and of generated videos. |
| `docs/measurements/` | RAM, latency, and roofline numbers from a named machine. |

## Perception

`stylus observe --image shot.png` reads one picture. `stylus observe` grabs the full virtual screen (every monitor) through `mss`. The desktop window starts that grab on a timer, default 8 seconds (`STYLUS_CAPTURE_INTERVAL`).

Each observation is a JSON line in `data/observations.jsonl` plus a JPEG no wider than 640 pixels in `data/frames/`. The record has a timestamp, a pixel hash, the OCR text, and UI rectangles. It does not keep the raw framebuffer.

OCR uses the Tesseract binary if it is on `PATH`. Ubuntu: `sudo apt-get install tesseract-ocr`. Windows: the UB Mannheim build, added to `PATH`. If the binary is missing, the record says `ocr_available: false` and the text is empty. Stylus does not invent words. Optional Apache-2.0 English weights (not a language model) can be fetched and checked:

```bash
python scripts/download_weights.py
```

That writes `models/tessdata/eng.traineddata` (about 4 MB, not committed).

UI detection is geometric. Rectangles are labeled window, button, icon, or text field from their shape. A COCO-trained YOLO is the wrong tool for that list, so it is not the default. If you have an open-licensed ONNX model that emits `[N, 6]` boxes as documented in `stylus.perception.detect`, set `STYLUS_ONNX_DETECTOR` to the file. ONNX Runtime is an optional extra (`pip install -e ".[onnx]"`).

A timing run on the development VM (not the N4020) is in [`docs/measurements/perception_vm.md`](docs/measurements/perception_vm.md). Re-measure with `python scripts/measure_perception.py` on the machine you care about.

![Geometric detector on a drawn UI](docs/screenshots/ui_detection.png)

## Learning

The language network is one GRU layer with byte embeddings: **326,865 parameters**, created at random. It is not pretrained. Chat text, OCR text, and training-field feedback are what it sees. A replay buffer keeps older examples; the newest half is protected and a high-priority older example is preferred over a new low-priority one when something has to be dropped.

A reply always includes a task tree. The tree is produced by splitting the sentence and expanding a short checklist for the domain (English, AI/ML words the user actually used, Python speed, desktop actions, or anything else). Those confidence numbers are planner priors. They are not sampled from the network.

The network's own continuation is withheld until it has taken at least 30 steps, seen at least 8 examples, and the last loss is under 2.5. Before that, the reply says the sample was withheld. Marking a reply **bad** trains the quality head and does not teach the language head to imitate that reply.

PyTorch is used when the CPU has AVX. The Celeron N4020 does not. Official PyTorch wheels are built with AVX (the wheel on the development VM reports AVX-512) and are not safe to import there, so that machine uses the NumPy implementation of the same network. Force either path with `STYLUS_BACKEND=numpy` or `STYLUS_BACKEND=torch`. Training bursts default to 2 seconds (`STYLUS_TRAIN_BURST_SECONDS`) and stop when the process RSS passes `STYLUS_MAX_RAM_MB` (default 512). PyTorch is limited to one thread.

On the development VM (not an N4020), building the PyTorch model raised process RSS from 31 MiB to **366 MiB**. The NumPy model, in a process that did not import PyTorch, was **40.5 MiB**. A training step on the short sentence above was 9.8 ms (PyTorch) and 18.6 ms (NumPy) on that Xeon. Details: [`docs/measurements/learning_vm.md`](docs/measurements/learning_vm.md).

## Assumptions

`assumptions/` holds one plain-text file per belief. The header carries the aspect name, a confidence, and whether the text is an initial hypothesis or a later edit. The files shipped with Stylus are short hypotheses at confidence 0.25–0.35. They are not weights and they are not a pretraining corpus.

A watcher polls the directory every 0.2 seconds. When a file changes and Stylus did not just write it, the aspect locks. A learned proposal will not overwrite that file. The body is passed to the trainer at high priority. A confidence the user wrote is kept; if they did not write one, the lock uses 0.9. Restarting reads `data/assumption_locks.json`, so the lock survives.

Chat replies quote assumptions whose words overlap the message, and they say when an assumption is locked.

## Text outputs

`stylus suggest file.py` reads the file and writes `outputs/code/<name>.suggestion.txt`. The source file is not modified. The suggestion Stylus knows how to draft is a loop that builds a string with `+` after `name = ""`: collect the pieces and `join` them. When that pattern is present, a speedup is measured on a small harness in this process and labeled as such. It is not a timing of the whole file and not an N4020 number. On the development VM, CPython 3.12, that harness (8000 one-character concatenations, best of 4) was about **1.3×** in favor of `join`. CPython can resize an unshared string in place, so the textbook quadratic gap does not show up. The suggestion file reports the ratio from the run that produced it. Other notes, such as `range(len(...))`, say that the speedup was not measured.

`stylus document "export the report"` writes `outputs/docs/<task>.txt`. The file lists the task tree, any OCR text and UI boxes from the latest observation, and the steps a person would take. Every step says it was not performed.

Both files start with a `stylus-output-v1` header (id, sha256 of the body, kind, time). The same record is appended to `outputs/registry.jsonl`.

A chat message that names an existing `.py` file or talks about a button, menu, or window writes the same files and says where they went.

## Video

`stylus video "open the export menu"` writes four short mp4 files:

| Folder | What it is |
| --- | --- |
| `outputs/videos/1_known/` | Stored captures when any exist, plus a drawn cursor path. |
| `outputs/videos/2_unseen_feasible/` | Not seen, but the planner's prior is at least 0.40. |
| `outputs/videos/3_speculative/` | Not seen, and the prior is lower than that. |
| `outputs/videos/4_self_review/` | What needs work, what mattered more, and what mattered less. |

Default size is 1280×720 at 4 fps, and a clip is capped at 45 seconds of content (under 60). Drawn frames have a red banner, `IMAGINED FRAME — NOT A CAPTURE`, and a red border.

![Imagined frame with a drawn pointer path](docs/screenshots/imagined_frame.png) Letterboxed captures are labeled `CAPTURE` and do not get that banner. A sibling `.txt` file carries the `stylus-output-v1` header. Nothing in the video was clicked or typed.

## Provenance

Every text file starts with `# stylus-output-v1`, an id, and a sha256 of the body. The same row is appended to `outputs/registry.jsonl`. Video frames carry a block watermark (`STYL` plus the first 4 bytes of the id) that is checked after the mp4 is encoded, and the container comment repeats the id.

`stylus ingest path --rating bad --why "..."` recognizes that file. The text is not treated as new outside information. The rating and the reason become a self-review example: what was most important, and what was less so. The same happens when OCR or a frame watermark shows our own output on screen: the observation is flagged `self_output` and is not added to the ordinary text examples. A later training-field rating attaches to that recognition.

## Profiling

`stylus profile file.py` runs a zero-argument function under `cProfile` in a subprocess and writes `outputs/code/<name>.profile.txt`. The source file is not modified. The report includes a micro-benchmark of this machine: float32 GEMM peak and a copy bandwidth, plus the ridge point (peak FLOP/s divided by bandwidth). If the code has no flop count Stylus can actually count, the report says the roofline fraction is not applicable. It does not invent one.

A counted GEMM is compared with that ceiling and labeled as a measurement on this host, not on an N4020.

On the development VM (Xeon, one thread, not an N4020) a cached float32 GEMM of n=256 reached **230 GFLOP/s** and a 32 MiB copy reached **34.3 GB/s**, ridge **6.7 FLOP/byte**. n=256 fits in cache, so the FLOP/s figure is an in-cache rate. Process RSS after that run was about 305 MiB, mostly the PyTorch library. Source: [`docs/measurements/roofline_vm.json`](docs/measurements/roofline_vm.json).

## ARC-AGI

`stylus arc score DIRECTORY` reads ARC-AGI-1/2 JSON tasks and scores them offline. The solver searches a small grid DSL, shortest program first, and keeps two guesses per test input. A guess counts only when every cell matches, including the height and width. The score is the mean over test outputs, which is the ARC Prize 2026 ARC-AGI-2 rule. A tiny ranker can break ties between equal-length programs. It starts at zero and is updated only from demonstration pairs, never from test outputs.

`pip install -e ".[arc]"` adds the MIT-licensed `arc-agi` package, which is the ARC-AGI-3 game toolkit. JSON solving does not import it and does not open a network connection. `stylus arc toolkit` says whether it is installed. `python scripts/download_arc.py` fetches the public Apache-2.0 JSON files into `models/arc/` (not committed).

On the public evaluation set, this DSL scored **0/167 test outputs (0.0%)** and **0/120 tasks**. On the public training set it scored **16/1076 (1.5%)**. Details: [`docs/measurements/arc_agi2_public.md`](docs/measurements/arc_agi2_public.md). That is not a leaderboard score. How to enter a contest, and why CC0 meets the published open-source rule, is in [`docs/arc_prize.md`](docs/arc_prize.md). The 2026 contest's submission deadline was 2 November 2026. Stylus does not submit.

## Cython

Three hot paths have optional compiled versions: grayscale statistics, replay index sampling, and the video caption blend. `stylus.native.BACKEND` is `cython` when they imported and `python` otherwise. Results match. The extensions are not compiled with AVX flags, so a N4020 can load them. Windows build steps, including MSVC Build Tools, are in [`docs/windows_build.md`](docs/windows_build.md).

```bash
python -m pip install -e ".[cython]"
python setup.py build_ext --inplace
```

`[project.optional-dependencies] cython` is setuptools and Cython. The build system requires `setuptools>=61`.

On this VM (Xeon, not an N4020), best of 5 after a warmup, the same algorithm in both languages:

| Hot path | Python | Cython | Ratio |
| --- | --- | --- | --- |
| Stats on a 1280×720 grayscale image | 1.89 ms | 1.32 ms | 1.43× |
| 1000 replay draws from 4000 weights | 79.8 ms | 0.40 ms | about 197× |
| Caption blend on 1280×720 | 0.63 ms | 0.24 ms | 2.65× |

The stats path is already mostly NumPy, so Cython does not change it much. The sampler ratio is a Python loop against the same loop compiled, not against a vectorized NumPy search. Source: [`docs/measurements/cython_bench.json`](docs/measurements/cython_bench.json).

## Status

The pieces described above are in the tree: capture, OCR, UI rectangles, the 326,865-parameter network and its NumPy twin, assumption files, text suggestions, four video folders, provenance, the profiler, and the optional Cython paths. What this program will not do is listed under Limitations. It is not a fluent chatbot, it does not click, and it does not edit code.

## Limitations

These limits are part of the design, not temporary wording.

- A network of about one million parameters, trained from scratch on the text one person shows it, learns slowly. It will not produce chatbot-quality English early, and it may never match a pretrained model of any size. Stylus is supposed to say when it is guessing and when a continuation was actually sampled from the local weights.
- Continual learning with a replay buffer reduces forgetting. It does not remove it.
- Screen reading depends on a local OCR binary and on a geometric UI detector. Both make mistakes. Optional ONNX weights, if you download them, are open-licensed perception models, not a language model.
- Official PyTorch wheels are often compiled with AVX. The N4020 does not have AVX. The learning build detects that and can run a NumPy implementation of the same small network instead of loading a wheel that would crash.
- Stylus can describe a click. It cannot perform one.
- Suggested speedups are either measured on the machine that ran the snippet or labeled as estimates. A roofline comparison uses a micro-benchmark on that same machine (peak FLOP/s and a copy bandwidth), not a datasheet fantasy for the N4020.
- Imagined video frames are synthesized drawings. They are marked on the picture. They are not evidence that the action happened.

## Tests

```bash
pytest
```

On Linux the GUI test needs Tk and a display. CI runs it under Xvfb. Tests do not capture a physical screen; later perception tests use in-memory images.

## Development

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/project_rules.md`](docs/project_rules.md). Windows notes for the optional Cython build are added with that build.
