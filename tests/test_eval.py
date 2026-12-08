"""Decisions, multi-label metrics, calibration, bootstrap."""
import numpy as np
import pytest

from ich.calibration import (apply_platt, balanced_train_rates, calibrate, ece, fit_calibration,
                             fit_platt, prior_shift)
from ich.decision import decide, fit_operating_points, hierarchy_any, tune_thresholds
from ich.metrics import bootstrap_ci, multilabel_report, subtype_confusion


def _data(n=4000, seed=0):
    """Separable multi-label data: subtype probabilities high exactly where the label is set."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n, 6), int)
    y[:, 1:] = rng.random((n, 5)) < [0.02, 0.1, 0.08, 0.1, 0.12]
    y[:, 0] = y[:, 1:].any(1)
    p = np.where(y == 1, rng.uniform(0.3, 0.6, y.shape), rng.uniform(0.0, 0.25, y.shape))
    return y, p


def test_separable_data_gives_perfect_f1():
    y, p = _data()
    thr = tune_thresholds(y, p, "f1")
    assert all(0.25 <= t <= 0.3 for t in thr)         # inside the gap between classes
    rep = multilabel_report(y, p, thr)
    assert all(v["f1"] == 1.0 for v in rep["per_class"].values())
    assert rep["exact_match"] == 1.0 and rep["hamming_loss"] == 0.0
    assert rep["multi_all_found"] == 1.0
    assert rep["cardinality_pred"] == pytest.approx(rep["cardinality_true"])


def test_fixed_half_threshold_undercounts_but_tuned_does_not():
    y, p = _data()
    r05 = multilabel_report(y, p, [0.5] * 6)
    rtuned = multilabel_report(y, p, tune_thresholds(y, p, "f1"))
    assert r05["cardinality_pred"] < r05["cardinality_true"]
    assert rtuned["multi_all_found"] > r05["multi_all_found"]


def test_sensitivity_mode_reaches_target():
    rng = np.random.default_rng(1)
    y = (rng.random((5000, 6)) < 0.1).astype(int); y[:, 0] = y[:, 1:].any(1)
    p = np.clip(y * 0.3 + rng.random(y.shape) * 0.7, 0, 1)        # overlapping classes
    thr = tune_thresholds(y, p, "sens")
    d = decide(p, thr)
    rec = (d & (y == 1)).sum(0) / y.sum(0)
    assert rec[0] >= 0.95 and (rec[1:] >= 0.80).all()


def test_hierarchy_subtype_forces_any():
    p = np.array([[0.1, 0.0, 0.0, 0.0, 0.0, 0.9]])
    d = decide(p, [0.5] * 6)
    assert d[0, 0] and d[0, 5]
    assert hierarchy_any(p)[0, 0] == 0.9 and p[0, 0] == 0.1      # original untouched


def test_class_without_positives_never_fires():
    y, p = _data()
    y[:, 1] = 0
    thr = tune_thresholds(y, p, "f1")
    assert thr[1] == 1.0


def test_operating_points_shape():
    y, p = _data()
    th = fit_operating_points(y, p, y[:50], p[:50])
    assert set(th["slice"]) == {"f1", "sens"} and len(th["series"]["f1"]) == 6


def test_confusion_shows_epidural_called_subdural():
    y = np.zeros((200, 6), int); y[:100, [0, 1]] = 1; y[100:150, [0, 5]] = 1
    p = np.zeros((200, 6)); p[:100, 5] = 0.9; p[100:150, 5] = 0.9; p[:, 0] = y[:, 0] * 0.9
    c = subtype_confusion(y, p, [0.5] * 6)
    assert c["epidural"]["epidural"] == 0.0 and c["epidural"]["subdural"] == 1.0
    assert c["subdural"]["subdural"] == 1.0 and "intraventricular" not in c


def test_bootstrap_resamples_patients_not_slices():
    y, p = _data(n=600)
    groups = np.repeat(np.arange(60), 10)
    ci = bootstrap_ci(y, p, groups, [0.28] * 6, n_boot=30)
    lo, hi = ci["auc_any"]
    assert lo <= hi <= 1.0 and "f1_subdural" in ci
    # a single patient -> every resample is identical -> zero-width interval
    ci1 = bootstrap_ci(y, p, np.zeros(len(y)), n_boot=5)
    assert ci1["ap_any"][0] == pytest.approx(ci1["ap_any"][1])


def test_ece_and_platt_fix_shifted_probabilities():
    rng = np.random.default_rng(2)
    true_p = rng.uniform(0.01, 0.5, 20000)
    y = (rng.random(20000) < true_p).astype(int)
    z = np.log(true_p / (1 - true_p))
    over = 1 / (1 + np.exp(-(1.7 * z + 1.5)))                 # over-confident, over-predicting
    assert ece(y, over) > 0.1 and ece(y, true_p) < 0.02
    a, b = fit_platt(y, over)
    fixed = apply_platt(over[:, None], [(a, b)])[:, 0]
    assert ece(y, fixed) < 0.02


def test_fit_calibration_cross_fit_decides():
    rng = np.random.default_rng(3)
    n = 6000
    true_p = rng.uniform(0.01, 0.4, (n, 6))
    y = (rng.random((n, 6)) < true_p).astype(int)
    groups = np.repeat(np.arange(n // 10), 10)
    bad = 1 / (1 + np.exp(-(2.0 * np.log(true_p / (1 - true_p)) + 1.5)))
    cal = fit_calibration(y, bad, groups)
    assert cal["method"] == "platt" and cal["wlogloss_cv"] < cal["wlogloss_raw"]
    assert calibrate(bad, cal).shape == bad.shape
    good = fit_calibration(y, true_p, groups)
    assert good["wlogloss_cv"] >= good["wlogloss_raw"] - 1e-3     # nothing (much) to gain
    assert np.allclose(calibrate(true_p, {"method": "none"}), true_p)


def test_prior_shift_undoes_balanced_sampling():
    rng = np.random.default_rng(4)
    n = 50000
    y = np.zeros((n, 6), int); y[:, 0] = rng.random(n) < 0.14; y[:, 5] = y[:, 0] & (rng.random(n) < 0.4)
    rates = balanced_train_rates(y, 1.5)
    assert rates[0] == pytest.approx(1 / 2.5, abs=1e-3)
    p_bal = np.full((n, 6), 0.0); p_bal[:, 0] = rates[0]; p_bal[:, 5] = rates[5]
    p_fix = prior_shift(p_bal, rates, y.mean(0))
    assert p_fix[0, 0] == pytest.approx(y[:, 0].mean(), abs=1e-3)


def test_weighted_scores_match_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score
    from ich.metrics import _SortedScores
    rng = np.random.default_rng(5)
    y = (rng.random(3000) < 0.1).astype(int)
    p = np.round(np.clip(y * 0.2 + rng.random(3000), 0, 1), 2)          # rounding creates ties
    w = rng.integers(0, 3, 3000).astype(float)
    auc, ap = _SortedScores(y, p).auc_ap(w)
    assert auc == pytest.approx(roc_auc_score(y, p, sample_weight=w), abs=1e-9)
    assert ap == pytest.approx(average_precision_score(y, p, sample_weight=w), abs=1e-9)
