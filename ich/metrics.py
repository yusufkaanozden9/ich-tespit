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


# ---------------------------------------------------------------- multi-label

def multilabel_report(y: np.ndarray, p: np.ndarray, thr) -> dict:
    """Thresholded multi-label metrics. y, p: (N, 6) in LABELS order; thr: 6 thresholds.

    Uses hierarchy-consistent decisions (decision.decide)."""
    from sklearn.metrics import average_precision_score
    from .decision import decide
    y = np.asarray(y).astype(bool)
    d = decide(p, thr)
    out: dict = {"thresholds": [float(t) for t in thr], "per_class": {}}
    for j, name in enumerate(LABELS):
        tp = int((d[:, j] & y[:, j]).sum()); fp = int((d[:, j] & ~y[:, j]).sum())
        fn = int((~d[:, j] & y[:, j]).sum()); tn = int((~d[:, j] & ~y[:, j]).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        out["per_class"][name] = {
            "precision": prec, "recall": rec,
            "specificity": tn / (tn + fp) if tn + fp else float("nan"),
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan"),
            "ap": float(average_precision_score(y[:, j], p[:, j])) if 0 < y[:, j].sum() < len(y) else float("nan"),
            "n_pos": int(y[:, j].sum()),
        }
    f1s = [v["f1"] for v in out["per_class"].values()]
    out["macro_f1"] = float(np.nanmean(f1s))
    ys, ds = y[:, 1:], d[:, 1:]
    tp, fp, fn = (ds & ys).sum(), (ds & ~ys).sum(), (~ds & ys).sum()
    out["micro_f1_subtypes"] = float(2 * tp / max(2 * tp + fp + fn, 1))
    out["exact_match"] = float((d == y).all(1).mean())
    out["hamming_loss"] = float((d != y).mean())
    pos = y[:, 0]
    out["cardinality_true"] = float(ys[pos].sum(1).mean()) if pos.any() else float("nan")
    out["cardinality_pred"] = float(ds[pos].sum(1).mean()) if pos.any() else float("nan")
    multi = ys.sum(1) >= 2
    out["n_multi"] = int(multi.sum())
    out["multi_all_found"] = float((ds[multi] >= ys[multi]).all(1).mean()) if multi.any() else float("nan")
    out["hierarchy_violation_raw"] = float((np.asarray(p)[:, 1:].max(1) > np.asarray(p)[:, 0] + 0.05).mean())
    return out


def subtype_confusion(y: np.ndarray, p: np.ndarray, thr) -> dict:
    """Row = true subtype, column = predicted subtype: share of slices with that true subtype
    in which the column subtype was called. Diagonal = recall; off-diagonal = co-calls/confusions
    (e.g. epidural read as subdural). 'none' = no subtype called at all."""
    from .decision import decide
    y = np.asarray(y).astype(bool)
    d = decide(p, thr)
    rows = {}
    for i, ti in enumerate(LABELS[1:], 1):
        m = y[:, i]
        if not m.any():
            continue
        r = {tj: float(d[m, j].mean()) for j, tj in enumerate(LABELS[1:], 1)}
        r["none"] = float((~d[m, 1:].any(1)).mean())
        r["n"] = int(m.sum())
        rows[ti] = r
    return rows


class _SortedScores:
    """One class's scores pre-sorted once, so each bootstrap resample is O(N) instead of a sort.

    A patient-level bootstrap resample = integer weights per slice (how often its patient was
    drawn). Weighted ROC AUC and average precision then follow from cumulative sums."""

    def __init__(self, y, p):
        order = np.argsort(-np.asarray(p, np.float64), kind="stable")
        ps = np.asarray(p, np.float64)[order]
        self.order = order
        self.y = np.asarray(y, np.float64)[order]
        self.last = np.r_[np.flatnonzero(ps[1:] != ps[:-1]), len(ps) - 1]   # end of each tie group

    def auc_ap(self, w):
        w = w[self.order]
        tp = np.cumsum(w * self.y)[self.last]; fp = np.cumsum(w * (1 - self.y))[self.last]
        P, N = tp[-1], fp[-1]
        if P <= 0 or N <= 0:
            return None
        tpr, fpr = np.r_[0, tp / P], np.r_[0, fp / N]
        auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))
        prec = tp / np.maximum(tp + fp, 1e-12)
        ap = float(np.sum(np.diff(np.r_[0, tp]) / P * prec))
        return auc, ap


def bootstrap_ci(y: np.ndarray, p: np.ndarray, groups, thr=None, n_boot: int = 1000,
                 seed: int = 0, alpha: float = 0.05) -> dict:
    """95% CIs for per-class AUC, AP (and F1 at thr) by resampling *groups* (patients) with
    replacement. Slices of one patient are not independent, so slices are never resampled alone."""
    from .decision import decide
    y = np.asarray(y); p = np.asarray(p)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = inv.max() + 1
    d = decide(p, thr) if thr is not None else None
    scorers = [_SortedScores(y[:, j], p[:, j]) for j in range(len(LABELS))]
    rng = np.random.default_rng(seed)
    stats: dict[str, list] = {}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)[inv].astype(np.float64)
        for j, name in enumerate(LABELS):
            r = scorers[j].auc_ap(w)
            if r is None:
                continue
            stats.setdefault(f"auc_{name}", []).append(r[0])
            stats.setdefault(f"ap_{name}", []).append(r[1])
            if d is not None:
                t = y[:, j] == 1
                tp = w[d[:, j] & t].sum()
                stats.setdefault(f"f1_{name}", []).append(2 * tp / max(w[d[:, j]].sum() + w[t].sum(), 1e-12))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: [float(np.percentile(v, lo)), float(np.percentile(v, hi))] for k, v in stats.items()}
