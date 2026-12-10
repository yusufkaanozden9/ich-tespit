"""Calibration: does a predicted 0.3 mean "bleeds 30% of the time"?

- ece / brier / reliability_curve: measure it.
- prior_shift: analytic fix for stage 1, which trains on balanced epochs (far more positives
  than reality) and therefore over-predicts.
- Platt scaling (a * logit + b per class), fitted on held-out data and kept only if it
  helps under cross-fitting (calibration.json); Predictor applies it when present.
"""
from __future__ import annotations

import json

import numpy as np

from .config import LABELS


def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(np.asarray(z, np.float64), -60, 60)))


def reliability_curve(y, p, n_bins: int = 15):
    """-> (bin mean prediction, bin observed rate, bin count), empty bins dropped."""
    y = np.asarray(y, np.float64); p = np.asarray(p, np.float64)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    cnt = np.bincount(b, minlength=n_bins)
    sp = np.bincount(b, p, minlength=n_bins); sy = np.bincount(b, y, minlength=n_bins)
    keep = cnt > 0
    return sp[keep] / cnt[keep], sy[keep] / cnt[keep], cnt[keep]


def ece(y, p, n_bins: int = 15) -> float:
    mp, my, c = reliability_curve(y, p, n_bins)
    return float((c * np.abs(mp - my)).sum() / c.sum())


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, np.float64) - np.asarray(y, np.float64)) ** 2))


def calibration_report(y, p) -> dict:
    """Per class ECE / Brier, plus mean prediction vs observed rate."""
    y = np.asarray(y); p = np.asarray(p)
    return {name: {"ece": ece(y[:, j], p[:, j]), "brier": brier(y[:, j], p[:, j]),
                   "mean_pred": float(p[:, j].mean()), "rate": float(y[:, j].mean())}
            for j, name in enumerate(LABELS)}


def prior_shift(p, rate_train, rate_true):
    """Bayes prior correction per class: logit += log-odds(true rate) - log-odds(training rate)."""
    shift = _logit(np.asarray(rate_true)) - _logit(np.asarray(rate_train))
    return _sigmoid(_logit(p) + shift[None, :])


def balanced_train_rates(y_train: np.ndarray, neg_ratio: float) -> np.ndarray:
    """Per-class positive rate seen by stage 1 in one balanced epoch
    (all 'any' positives + neg_ratio x as many negatives)."""
    y_train = np.asarray(y_train, np.float64)
    if neg_ratio <= 0:
        return y_train.mean(0)
    pos = y_train[:, 0] == 1
    n_pos = int(pos.sum())
    n = n_pos + min(int((~pos).sum()), int(round(neg_ratio * n_pos)))
    return y_train[pos].sum(0) / n


# ---------------------------------------------------------------- Platt scaling

def fit_platt(y, p, iters: int = 50) -> tuple[float, float]:
    """1-D logistic regression on the logit, by Newton's method (2 parameters, tiny ridge)."""
    x = _logit(p); y = np.asarray(y, np.float64)
    a, b = 1.0, 0.0
    for _ in range(iters):
        q = _sigmoid(a * x + b)
        w = q * (1 - q)
        g = np.array([((q - y) * x).sum() + 1e-3 * (a - 1), (q - y).sum()])
        H = np.array([[(w * x * x).sum() + 1e-3, (w * x).sum()], [(w * x).sum(), w.sum() + 1e-9]])
        step = np.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-8:
            break
    return float(a), float(b)


def apply_platt(p, params) -> np.ndarray:
    """params: list of (a, b) per class, or None for identity."""
    p = np.asarray(p, np.float64)
    if params is None:
        return p
    a = np.array([q[0] for q in params]); b = np.array([q[1] for q in params])
    return _sigmoid(a[None, :] * _logit(p) + b[None, :])


def fit_calibration(y, p, groups, folds: int = 2, seed: int = 0) -> dict:
    """Fit Platt per class and decide by group-wise cross-fitting whether it helps.

    Returns {"method": "platt"|"none", "params": [...], "wlogloss_raw", "wlogloss_cv"}.
    """
    from .metrics import weighted_log_loss
    y = np.asarray(y); p = np.asarray(p, np.float64); groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(uniq, rng.integers(0, folds, len(uniq))))
    f = np.array([fold_of[g] for g in groups])
    cv = np.empty_like(p)
    for k in range(folds):
        tr, te = f != k, f == k
        if not te.any() or not tr.any():
            cv[te] = p[te]; continue
        prm = [fit_platt(y[tr, j], p[tr, j]) for j in range(p.shape[1])]
        cv[te] = apply_platt(p[te], prm)
    raw, cal = weighted_log_loss(y, p), weighted_log_loss(y, cv)
    params = [fit_platt(y[:, j], p[:, j]) for j in range(p.shape[1])]
    return {"method": "platt" if cal < raw else "none", "params": params,
            "wlogloss_raw": raw, "wlogloss_cv": cal, "labels": LABELS}


def calibrate(p, cal: dict | None) -> np.ndarray:
    if not cal or cal.get("method") != "platt":
        return np.asarray(p, np.float64)
    return apply_platt(p, cal["params"])


def save_calibration(cal: dict, path: str):
    with open(path, "w") as f:
        json.dump(cal, f, indent=2)


def load_calibration(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def reliability_plot(y, curves: dict, path: str, n_bins: int = 15):
    """curves: name -> (N, 6) probabilities. One panel per class."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = np.asarray(y)
    fig, axes = plt.subplots(1, len(LABELS), figsize=(3.2 * len(LABELS), 3.4))
    for j, (ax, name) in enumerate(zip(axes, LABELS)):
        ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
        for cname, p in curves.items():
            mp, my, _ = reliability_curve(y[:, j], np.asarray(p)[:, j], n_bins)
            ax.plot(mp, my, marker="o", ms=3, label=f"{cname} (ECE {ece(y[:, j], np.asarray(p)[:, j]):.3f})")
        ax.set_title(name, fontsize=9); ax.set_xlabel("predicted"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(fontsize=6, loc="upper left")
    axes[0].set_ylabel("observed")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
