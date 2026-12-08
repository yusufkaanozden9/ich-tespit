"""Re-analyse a test_predictions.csv written by ich.train_seq (CPU, seconds to minutes).

    python scripts/analyze_predictions.py <test_predictions.csv> [--thresholds thresholds.json]
           [--n-boot 1000] [--out report.json]

Without a thresholds file it uses 0.5 for every class and prints what F1-optimal
thresholds would be. Those are tuned on the test set itself, so they are optimistic
and for diagnosis only. Real thresholds come from the stage-2 holdout (thresholds.json).
Older CSVs have no patient_id column; the bootstrap then resamples whole scans.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ich.config import LABELS  # noqa: E402
from ich.decision import load_thresholds, tune_thresholds  # noqa: E402
from ich.report import full_report, headline  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--thresholds")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    d = pd.read_csv(a.csv)
    group_col = "patient_id" if "patient_id" in d.columns else "series_id"
    ids = list(dict.fromkeys(d.series_id))
    g = {s: x for s, x in d.groupby("series_id", sort=False)}
    labels = {s: g[s][LABELS].values for s in ids}
    pat = {s: g[s][group_col].iloc[0] for s in ids}
    th_file = load_thresholds(a.thresholds) if a.thresholds else None
    out = {}
    for stage, key in (("p1", "stage1"), ("p2", "stage2")):
        probs = {s: g[s][[f"{stage}_{c}" for c in LABELS]].values for s in ids}
        if th_file:
            th = th_file["stage1"] if key == "stage1" and "stage1" in th_file else th_file
        else:
            half = [0.5] * len(LABELS)
            th = {"slice": {"f1": half, "sens": half}, "series": {"f1": half, "sens": half}}
        rep = full_report(labels, probs, ids, pat, th, a.n_boot)
        if not th_file:
            y = np.concatenate([labels[s] for s in ids]); p = np.concatenate([probs[s] for s in ids])
            rep["oracle_f1_thresholds_on_test"] = dict(zip(LABELS, tune_thresholds(y, p, "f1")))
        out[key] = rep
        print(f"== {key} ({'thresholds.json' if th_file else 'threshold 0.5'}; bootstrap by {group_col})")
        print(headline(rep))
        c = rep["confusion"]
        short = dict(zip(LABELS[1:], ["EDH", "IPH", "IVH", "SAH", "SDH"]))
        print("  true subtype -> share of its slices in which each subtype was called "
              "(diagonal = sensitivity; off-diagonal = co-existing bleeds or confusion):")
        for t, row in c.items():
            print(f"    {short[t]} (n={row['n']:5d}) " + " ".join(f"{short[k]} {row[k]:.2f}" for k in LABELS[1:])
                  + f"  none {row['none']:.2f}")
        if not th_file:
            print("  oracle F1 thresholds (on test, diagnosis only):", rep["oracle_f1_thresholds_on_test"])
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
