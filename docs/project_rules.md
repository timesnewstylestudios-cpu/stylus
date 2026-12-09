# Project rules

## Honest numbers

Report a measurement only if this repository produced it, and name the machine. The target computer is an Intel Celeron N4020 (2 cores / 2 threads, 1.1 GHz base, up to 2.8 GHz burst, no AVX) with 4 GB of RAM, usually on Windows. A result from GitHub-hosted runners or from a development VM is a result about that runner or that VM.

When a figure is not measured, call it an estimate and write the method in the same file. Do not fill in a peak FLOP/s, a speedup, or a RAM total from a spec sheet and present it as a Stylus benchmark.

## Screenshots

Pictures of the window, of generated frames, and of failure cases live in `docs/screenshots/`. A screenshot is evidence of what the pixels were, not evidence of a measurement, unless the image is itself the thing being discussed.

## Behavior boundaries

Stylus observes the desktop and writes files. It does not synthesize mouse or keyboard input. It does not modify source code, including its own. Suggested edits are text files.

Learning uses a small local network trained from what the running program is shown. Hosted model APIs and downloaded language-model weights are out of bounds. Open-licensed OCR or detector weights may be downloaded by a script and must stay out of git when they are large.

## License

The project is CC0 1.0 Universal. The full legal text is the `LICENSE` file.
