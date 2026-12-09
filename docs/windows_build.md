# Building Stylus on Windows

Stylus runs on Python 3.12 or newer. The optional Cython extensions speed up grayscale statistics, replay sampling, and the video caption blend. Without them, the same functions run in pure Python.

The target laptop is an Intel Celeron N4020: 2 cores, 1.1 GHz base, no AVX, 4 GB of RAM. Two consequences:

- Do not import an official PyTorch wheel on that CPU. Those wheels are built with AVX (the wheel measured in `docs/measurements/` reports AVX-512) and can crash with an illegal instruction. Stylus checks for AVX and uses the NumPy network when AVX is missing. You can also set `STYLUS_BACKEND=numpy`.
- The extensions are compiled with the toolchain's default x64 code generation. This repository does not pass `/arch:AVX`. That keeps the binaries runnable on the N4020.

## Compiler

Install **Microsoft C++ Build Tools** (Visual Studio Build Tools 2022). The workload that matters is **Desktop development with C++**. A full Visual Studio install is not required. The Build Tools window is the supported path; the Cython job on GitHub's `windows-latest` runner uses the same compiler family.

Python from python.org is 64-bit. Match that. A 32-bit interpreter will not load a 64-bit extension.

## Install

From a command prompt, in the repository:

```bat
py -3.12 -m pip install --upgrade pip
py -3.12 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
py -3.12 -m pip install -e ".[dev,cython]"
py -3.12 setup.py build_ext --inplace
py -3.12 -c "from stylus.native import BACKEND; print(BACKEND)"
```

`BACKEND` prints `cython` when the three extensions imported, and `python` when they did not. `[project.optional-dependencies] cython` installs setuptools and Cython. The build-system requirement is `setuptools>=61`.

Tesseract is separate. The UB Mannheim build is the usual Windows package; add its directory to `PATH`. If it is missing, OCR records say so and the text is empty. `python scripts/download_weights.py` fetches the Apache-2.0 fast English model into `models/tessdata/` and checks its sha256. That file is not committed.

## Run

```bat
py -3.12 -m stylus gui
```

On a 4 GB machine set a RAM ceiling so training stops before the process crowds out Windows:

```bat
set STYLUS_MAX_RAM_MB=512
set STYLUS_TRAIN_BURST_SECONDS=0.5
set STYLUS_BACKEND=numpy
```

`STYLUS_BACKEND=numpy` is the right default on the N4020 even if a torch wheel happens to import, because a crash on the first GEMM is worse than a slower step. The NumPy network is the same shape (326,865 parameters).

## Tests

```bat
py -3.12 -m pytest
```

Perception tests do not need a physical display. The GUI test skips itself if Tk cannot open a window.
