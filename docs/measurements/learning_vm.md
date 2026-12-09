# Learning timing and memory

Measured at 2026-12-09T12:40:00Z on `Linux-6.18.67+-x86_64 | Intel(R) Xeon(R) Processor`.

This is not an Intel Celeron N4020. The network is a 1-layer GRU, hidden size 192, byte vocabulary 270: **326,865 parameters** (about 1.3 MB of fp32 weights). Batch size 1. Sequence: "the cat sat on the mat." repeated three times.

| Path | RSS after the model is built | Time per step | Loss after a short run |
| --- | --- | --- | --- |
| PyTorch, 1 thread | 365.9 MiB (31.2 MiB before the library) | 9.8 ms | 4.635 after 10 steps |
| NumPy | 40.5 MiB (13.8 MiB before import) | 18.6 ms | 5.537 after 10 steps |

The PyTorch RSS is the library, not the weights. That wheel reports AVX-512. An N4020 has no AVX, so it has to use the NumPy path. The NumPy milliseconds-per-step number is still from this Xeon; an N4020 will take longer. The NumPy RSS was measured in a process that did not import PyTorch.

Both numbers are from `docs/measurements/learning_vm.json`.
