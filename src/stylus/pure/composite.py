"""Blend a horizontal bar into an RGB uint8 image, in place."""

from __future__ import annotations

import numpy as np


def blend_bar(
    rgb: np.ndarray,
    y0: int,
    y1: int,
    red: int,
    green: int,
    blue: int,
    alpha: float,
) -> None:
    image = np.asarray(rgb)
    if y1 <= y0 or alpha <= 0:
        return
    y0 = max(0, y0)
    y1 = min(image.shape[0], y1)
    keep = 1.0 - float(alpha)
    color = np.array([red, green, blue], dtype=np.float64)
    band = image[y0:y1].astype(np.float64)
    image[y0:y1] = np.clip(band * keep + color * float(alpha), 0, 255).astype(np.uint8)
