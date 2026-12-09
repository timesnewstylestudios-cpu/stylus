"""Peak FLOP/s and copy bandwidth for the machine running this process."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from stylus.cpuflags import has_avx
from stylus.resources import host_summary


@dataclass
class MachineLimits:
    host: str
    device: str
    peak_gflops: float
    bandwidth_gbs: float
    ridge_flops_per_byte: float
    matmul_n: int
    copy_mib: float
    not_the_target_machine: bool = True

    def as_text(self) -> str:
        return (
            f"Host: {self.host}\n"
            f"Kernel: {self.device}\n"
            f"Peak: {self.peak_gflops:.3f} GFLOP/s from a float32 GEMM of n={self.matmul_n} "
            "(2*n^3 operations, best of 3 after warmup).\n"
            f"Copy bandwidth: {self.bandwidth_gbs:.3f} GB/s moving {self.copy_mib:.1f} MiB "
            "(read plus write, best of 3 after warmup).\n"
            f"Ridge point: {self.ridge_flops_per_byte:.3f} FLOP/byte.\n"
            "This is not an Intel Celeron N4020 measurement unless this process is running on one.\n"
        )


def measure_limits(matmul_n: int = 256, copy_bytes: int = 32 * 1024 * 1024) -> MachineLimits:
    use_torch = has_avx()
    if use_torch:
        try:
            import torch
        except Exception:
            use_torch = False
    if use_torch:
        peak, device = _torch_peak(matmul_n)
        bandwidth = _torch_bandwidth(copy_bytes)
    else:
        peak, device = _numpy_peak(matmul_n)
        bandwidth = _numpy_bandwidth(copy_bytes)
    ridge = peak / bandwidth if bandwidth > 0 else 0.0
    return MachineLimits(
        host=host_summary(),
        device=device,
        peak_gflops=peak / 1e9,
        bandwidth_gbs=bandwidth / 1e9,
        ridge_flops_per_byte=ridge,
        matmul_n=matmul_n,
        copy_mib=copy_bytes / (1024 * 1024),
    )


def achieved_fraction(limits: MachineLimits, flops: float, seconds: float, bytes_moved: float) -> str:
    """Compare a counted kernel to the measured ceiling. Refuse to invent flops."""

    if flops <= 0 or seconds <= 0 or bytes_moved <= 0:
        return (
            "Roofline fraction: not applicable. No flop count was estimated for this code. "
            "The machine limits are the ceiling a numeric kernel on this host could hit, "
            "not a score for this file."
        )
    achieved = flops / seconds
    intensity = flops / bytes_moved
    roof = min(limits.peak_gflops * 1e9, limits.bandwidth_gbs * 1e9 * intensity)
    if roof <= 0:
        return "Roofline fraction: not applicable. The measured ceiling was zero."
    fraction = achieved / roof
    return (
        f"Achieved {achieved / 1e9:.3f} GFLOP/s at {intensity:.2f} FLOP/byte, "
        f"which is {fraction:.1%} of the roofline on this host "
        f"(min of peak and bandwidth times intensity). Not an N4020 figure."
    )


def _best(fn, repeats: int = 3) -> float:
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return min(samples)


def _torch_peak(n: int) -> tuple[float, str]:
    import torch

    torch.set_num_threads(1)
    a = torch.randn(n, n)
    b = torch.randn(n, n)

    def run() -> None:
        torch.mm(a, b)

    seconds = _best(run)
    return (2.0 * n * n * n) / seconds, "torch.mm float32, 1 thread"

def _torch_bandwidth(nbytes: int) -> float:
    import torch

    count = nbytes // 4
    src = torch.randn(count)
    dst = torch.empty(count)

    def run() -> None:
        dst.copy_(src)

    seconds = _best(run)
    return (2.0 * nbytes) / seconds


def _numpy_peak(n: int) -> tuple[float, str]:
    a = np.random.randn(n, n).astype(np.float32)
    b = np.random.randn(n, n).astype(np.float32)

    def run() -> None:
        a @ b

    seconds = _best(run)
    return (2.0 * n * n * n) / seconds, "numpy float32 matmul"


def _numpy_bandwidth(nbytes: int) -> float:
    count = nbytes // 4
    src = np.random.randn(count).astype(np.float32)
    dst = np.empty(count, dtype=np.float32)

    def run() -> None:
        np.copyto(dst, src)

    seconds = _best(run)
    return (2.0 * nbytes) / seconds
