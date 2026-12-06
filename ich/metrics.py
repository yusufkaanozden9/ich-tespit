"""Evaluation metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from .config import LABEL_WEIGHTS, LABELS


def weighted_log_loss(y: np.ndarray, p: np.ndarray, weights=LABEL_WEIGHTS, eps: float = 1e-7) -> float:
    """RSNA 2019 metric: per-row weighted mean of binary log losses, averaged over rows.

    y, p: (N, 6) in LABELS order.
    """
    y = np.asarray(y, np.float64)
    p = np.clip(np.asarray(p, np.float64), eps, 1 - eps)
    w = np.asarray(weights, np.float64)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float((ll * w).sum(1).mean() / w.sum())


def per_class_auc(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    out = {}
    for j, name in enumerate(LABELS):
        if 0 < y[:, j].sum() < len(y):
            out[name] = float(roc_auc_score(y[:, j], p[:, j]))
        else:
            out[name] = float("nan")
    return out


def summarize(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    d = {"wlogloss": weighted_log_loss(y, p)}
    d.update({f"auc_{k}": v for k, v in per_class_auc(y, p).items()})
    return d
