"""Synthetic camera faults on BGR uint8 images. Deterministic given the rng."""

from __future__ import annotations

import cv2
import numpy as np


def blur(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)


def lowlight(img: np.ndarray, scale: float, rng: np.random.Generator) -> np.ndarray:
    f = (img.astype(np.float64) / 255 * scale) ** 1.5
    f = rng.poisson(f * 255) / 255  # shot noise grows relative to the signal as light drops
    return np.clip(f * 255, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, quality: float, rng: np.random.Generator) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


CORRUPTIONS = {"blur": blur, "lowlight": lowlight, "jpeg": jpeg, "noise": noise}
