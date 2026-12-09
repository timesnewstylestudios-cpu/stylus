"""Mean, standard deviation, and horizontal edge energy of a grayscale image."""

from __future__ import annotations

import numpy as np


def image_stats(gray: np.ndarray) -> tuple[float, float, float]:
    image = np.asarray(gray, dtype=np.uint8)
    height, width = image.shape
    count = height * width
    if count == 0:
        return 0.0, 0.0, 0.0
    total = int(image.sum())
    mean = total / count
    variance = float(((image.astype(np.float64) - mean) ** 2).sum() / count)
    if width < 2:
        edge = 0.0
    else:
        delta = np.abs(image[:, 1:].astype(np.int16) - image[:, :-1].astype(np.int16))
        edge = float(delta.sum()) / (height * (width - 1))
    return float(mean), variance ** 0.5, edge
