"""Multi-label decisions: one threshold per class, two operating points.

The model outputs 6 independent sigmoid probabilities. A slice (or scan) can hold
several bleed types at once. A single 0.5 cut-off is too strict for the rare subtypes,
so thresholds are tuned per class on held-out data (never on test):

  "f1"   - the threshold that maximises F1 for that class (balanced operating point)
  "sens" - the highest threshold that still reaches a target sensitivity
           (screening operating point: any >= 0.95, subtypes >= 0.80)

Hierarchy: if any subtype is called positive, "any" is positive too. Decisions use
p_any_eff = max(p_any, max subtype p); the probabilities themselves are not changed.
"""
from __future__ import annotations

import json

import numpy as np

from .config import LABELS

GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
SENS_TARGETS = [0.95] + [0.80] * (len(LABELS) - 1)
MODES = ("f1", "sens")


def _counts(y: np.ndarray, p: np.ndarray, grid: np.ndarray = GRID):
    """TP, FP, FN for 'p >= t' at every t in grid (vectorised by sorting)."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, np.float64)
    order = np.sort(p)
    pos = np.sort(p[y])
    n_ge = len(order) - np.searchsorted(order, grid, side="left")     # predicted positive
    tp = len(pos) - np.searchsorted(pos, grid, side="left")
    fp = n_ge - tp
    fn = len(pos) - tp
    return tp, fp, fn


def _tune_one(y, p, mode: str, target: float) -> float:
    tp, fp, fn = _counts(y, p)
    if tp.max(initial=0) == 0 and fn.max(initial=0) == 0:       # no positives at all: never fire
        return 1.0
    if mode == "f1":
        f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        return float(GRID[int(np.argmax(f1))])                   # first max = lowest such threshold
    if mode == "sens":
        rec = tp / np.maximum(tp + fn, 1)
        ok = np.flatnonzero(rec >= target)
        return float(GRID[ok[-1]]) if len(ok) else float(GRID[0])
    raise ValueError(mode)


def tune_thresholds(y: np.ndarray, p: np.ndarray, mode: str = "f1", targets=SENS_TARGETS) -> list[float]:
    """y, p: (N, 6). Returns one threshold per class.

    Subtype thresholds are tuned on hierarchy-free probabilities; 'any' on p_any_eff,
    since that is what decide() compares against it."""
    p = hierarchy_any(p)
    return [_tune_one(y[:, j], p[:, j], mode, targets[j]) for j in range(y.shape[1])]


def hierarchy_any(p: np.ndarray) -> np.ndarray:
    """Copy of p with p_any replaced by max(p_any, max subtype)."""
    q = np.array(p, np.float64, copy=True)
    q[:, 0] = np.maximum(q[:, 0], q[:, 1:].max(1))
    return q


def decide(p: np.ndarray, thr) -> np.ndarray:
    """(N, 6) probabilities -> (N, 6) bool decisions, hierarchy-consistent."""
    d = hierarchy_any(p) >= np.asarray(thr)[None, :]
    d[:, 0] |= d[:, 1:].any(1)
    return d


def series_max(per_series: dict, ids) -> np.ndarray:
    """dict series_id -> (S, 6) array  ->  (n_series, 6) max over slices."""
    return np.stack([np.asarray(per_series[s]).max(0) for s in ids])


def fit_operating_points(y_slice, p_slice, y_series, p_series) -> dict:
    """Thresholds for slices and for scans (max over slices), both modes."""
    return {
        "labels": LABELS,
        "sens_targets": SENS_TARGETS,
        "slice": {m: tune_thresholds(y_slice, p_slice, m) for m in MODES},
        "series": {m: tune_thresholds(y_series, p_series, m) for m in MODES},
    }


def save_thresholds(th: dict, path: str):
    with open(path, "w") as f:
        json.dump(th, f, indent=2)


def load_thresholds(path: str) -> dict:
    with open(path) as f:
        th = json.load(f)
    if th.get("labels") != LABELS:
        raise ValueError(f"threshold file labels {th.get('labels')} != {LABELS}")
    return th
