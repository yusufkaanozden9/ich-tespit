"""One function that turns per-series predictions into the full evaluation report.

Used by train_seq (final test report) and scripts/analyze_predictions.py.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .calibration import calibration_report
from .config import LABELS
from .decision import MODES, series_max
from .metrics import bootstrap_ci, multilabel_report, subtype_confusion, summarize


def stack(d: dict, ids) -> np.ndarray:
    return np.concatenate([np.asarray(d[s]) for s in ids])


def _per_class(fn, y, p) -> dict:
    return {name: float(fn(y[:, j], p[:, j])) if 0 < y[:, j].sum() < len(y) else float("nan")
            for j, name in enumerate(LABELS)}


def full_report(labels: dict, probs: dict, ids, patient_of: dict, th: dict, n_boot: int = 1000) -> dict:
    """labels/probs: series_id -> (S, 6). th: decision.fit_operating_points() output."""
    ids = list(ids)
    y, p = stack(labels, ids), stack(probs, ids)
    ys, ps = series_max(labels, ids), series_max(probs, ids)
    groups = np.concatenate([[patient_of[s]] * len(labels[s]) for s in ids])
    sgroups = np.array([patient_of[s] for s in ids])
    rep = summarize(y, p)
    rep.update({
        # kept from the first report format
        "series_auc_any": float(roc_auc_score(ys[:, 0], ps[:, 0])) if 0 < ys[:, 0].sum() < len(ys) else float("nan"),
        "n_series": len(ids), "n_pos_series": int(ys[:, 0].sum()), "n_slices": int(len(y)),
        "ap": _per_class(average_precision_score, y, p),
        "series_auc": _per_class(roc_auc_score, ys, ps),
        "series_ap": _per_class(average_precision_score, ys, ps),
        "multilabel": {m: multilabel_report(y, p, th["slice"][m]) for m in MODES},
        "series_multilabel": {m: multilabel_report(ys, ps, th["series"][m]) for m in MODES},
        "confusion": subtype_confusion(y, p, th["slice"]["f1"]),
        "calibration": calibration_report(y, p),
    })
    if n_boot:
        rep["ci95"] = bootstrap_ci(y, p, groups, th["slice"]["f1"], n_boot=n_boot)
        rep["series_ci95"] = bootstrap_ci(ys, ps, sgroups, th["series"]["f1"], n_boot=n_boot)
    return rep


def headline(rep: dict) -> str:
    """Short human-readable summary of a full_report()."""
    m = rep["multilabel"]["f1"]
    lines = [f"wlogloss {rep['wlogloss']:.4f} · scan AUC any {rep['series_auc_any']:.4f} · "
             f"subtypes per bleeding slice true {m['cardinality_true']:.2f} / predicted {m['cardinality_pred']:.2f} · "
             f"all subtypes found in multi-bleed slices {m['multi_all_found']:.1%}"]
    for name in LABELS:
        c = m["per_class"][name]
        ci = rep.get("ci95", {}).get(f"ap_{name}")
        cis = f" [{ci[0]:.3f}-{ci[1]:.3f}]" if ci else ""
        lines.append(f"  {name:17s} AP {c['ap']:.3f}{cis}  F1 {c['f1']:.3f}  sens {c['recall']:.3f}  "
                     f"spec {c['specificity']:.4f}  thr {m['thresholds'][LABELS.index(name)]:.2f}")
    return "\n".join(lines)
