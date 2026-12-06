"""CT intensity handling: raw -> Hounsfield units -> windowed uint8, head crop.

The same functions are used by offline preprocessing and by the demo app,
so training and inference images are produced identically.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import IMG_SIZE, WINDOWS


def to_hu(raw: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    return raw.astype(np.float32) * np.float32(slope) + np.float32(intercept)


def apply_window(hu: np.ndarray, center: float, width: float) -> np.ndarray:
    lo = center - width / 2.0
    out = (hu - lo) * (255.0 / width)
    return np.clip(out, 0, 255).astype(np.uint8)


def to_rgb_windows(hu: np.ndarray, windows=WINDOWS) -> np.ndarray:
    """(H, W) HU -> (H, W, 3) uint8, one CT window per channel."""
    return np.dstack([apply_window(hu, c, w) for c, w in windows])


def head_mask(hu: np.ndarray, threshold: float = -300.0) -> np.ndarray:
    """Largest connected component above `threshold` HU (drops table / noise)."""
    small = cv2.resize(hu, (128, 128), interpolation=cv2.INTER_AREA)
    mask = (small > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros(hu.shape, bool)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == biggest).astype(np.uint8)
    return cv2.resize(m, (hu.shape[1], hu.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def series_bbox(hus: list[np.ndarray], margin: float = 0.05) -> tuple[int, int, int, int]:
    """Square (y0, y1, x0, x1) box covering the head on every slice of a series.

    One box per series keeps neighbouring slices aligned for 2.5D stacking.
    Falls back to the full image if no head is found.
    """
    h, w = hus[0].shape
    masks = [head_mask(hu) for hu in hus]
    areas = np.array([m.sum() for m in masks])
    union = np.zeros((h, w), bool)
    # Only slices showing a large head cross-section: on the top/bottom slices
    # the largest object is often the head holder, which would blow up the box.
    for m, a in zip(masks, areas):
        if areas.max() > 0 and a >= 0.5 * areas.max():
            union |= m
    ys, xs = np.nonzero(union)
    if len(ys) == 0:
        return 0, h, 0, w
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = max(y1 - y0, x1 - x0)
    side = int(round(side * (1 + 2 * margin)))
    side = min(side, min(h, w))
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    y0 = int(round(cy - side / 2)); x0 = int(round(cx - side / 2))
    y0 = min(max(y0, 0), max(h - side, 0)); x0 = min(max(x0, 0), max(w - side, 0))
    return y0, min(y0 + side, h), x0, min(x0 + side, w)


def preprocess_series(hus: list[np.ndarray], size: int = IMG_SIZE) -> list[np.ndarray]:
    """Ordered list of HU slices -> list of (size, size, 3) uint8 images."""
    y0, y1, x0, x1 = series_bbox(hus)
    out = []
    for hu in hus:
        crop = hu[y0:y1, x0:x1]
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
        out.append(to_rgb_windows(crop))
    return out
