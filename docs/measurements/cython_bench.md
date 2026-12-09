# Cython hot-path timings

Measured on `Linux-6.18.67+-x86_64 | Intel(R) Xeon(R) Processor`. This is not an Intel Celeron N4020. Best of 5 after one warmup. Re-run `python scripts/bench_native.py` on the machine you care about.

| Hot path | Python | Cython | Ratio |
| --- | --- | --- | --- |
| `image_stats` on 1280×720 uint8 | 1.889 ms | 1.322 ms | 1.43× |
| 1000 samples from 4000 weights | 79.768 ms | 0.404 ms | 197× |
| `blend_bar` on 1280×720 RGB | 0.633 ms | 0.239 ms | 2.65× |

`image_stats` in Python is already a NumPy reduction, so the compiled loop is only a little faster. The sampler ratio is the interpreter walking a cumulative sum versus the same walk in C. It is not a comparison against `np.searchsorted`.
