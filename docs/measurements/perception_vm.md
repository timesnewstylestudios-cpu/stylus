# Perception timing

Measured at 2026-12-09T12:32:58+00:00 on `Linux-6.18.67+-x86_64-with-glibc2.39 | Intel(R) Xeon(R) Processor`.

This is not an Intel Celeron N4020. The target machine is an N4020 (2 cores, 1.1 GHz, 4 GB RAM). Expect these times to be slower there. Re-run `python scripts/measure_perception.py` on that machine and replace this file with its output.

Scene: 1280x720 synthetic UI, drawn rectangles, not a photograph. OpenCV threads: 1. Elements found: 4.

Geometry detector median 5.5 ms (min 4.95, max 5.58, 5 repeats).
OCR median 106.68 ms (min 106.07, max 110.86, 3 repeats).
Process RSS after the loops: 96.2 MiB. That includes the interpreter and the libraries already imported, not only the detector.

time.perf_counter around detect_ui and TesseractOCR.read, after one unrecorded warmup call. RSS is VmRSS of this process after the loops, including the Python interpreter and libraries.
