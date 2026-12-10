"""Stage 2: train the series-level GRU on stage-1 features, then report test results.

Stage 2 is trained on the *val* split, whose slices stage 1 never trained on
(training it on train-split features would teach it to trust over-confident
stage-1 outputs). A small part of val is held out for model selection. The
test split is touched once, at the end, for both stages.

    python -m ich.train_seq --feats-dir .../stage1 --out .../stage2 [--meta metadata.csv]
    python -m ich.train_seq --feats-dir ... --out ... --eval-only .../stage2/seq_best.pt   # no retraining
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import LABEL_WEIGHTS, LABELS
from .dataset import SeriesFeatureDataset, pad_collate
from .extract import load_feats
from .meta import patient_bucket
from .calibration import (balanced_train_rates, calibrate, fit_calibration, prior_shift,
                          reliability_plot, save_calibration)
from .decision import fit_operating_points, save_thresholds, series_max
from .metrics import summarize
from .model import SeqModel, weighted_bce
from .report import full_report, headline


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))   # clip: no overflow warning, same result


@torch.no_grad()
def run_predict(model, loader, device):
    model.eval()
    out = {}
    for F_, L, Y, M, ids in loader:
        z = model(F_.to(device), L.to(device), M.to(device)).cpu().numpy()
        for b, s in enumerate(ids):
            out[s] = z[b, : int(M[b].sum())]
    return out


def stack(d: dict, ids):
    return np.concatenate([d[s] for s in ids])


def sig_dict(d: dict) -> dict:
    return {s: sigmoid(v) for s, v in d.items()}




def train(args, in_dim, fit_dl, hold_dl, hold, y_hold_sl, device):
    model = SeqModel(in_dim, hidden=args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    w = torch.tensor(LABEL_WEIGHTS, device=device)
    best, best_state = float("inf"), None
    for ep in range(args.epochs):
        model.train()
        for F_, L, Y, M, _ in fit_dl:
            F_, L, Y, M = F_.to(device), L.to(device), Y.to(device), M.to(device)
            F_ = F_ + 0.1 * torch.randn_like(F_)  # light feature noise against overfitting
            loss = weighted_bce(model(F_, L, M), Y, w, M.float())
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        pr = run_predict(model, hold_dl, device)
        m = summarize(y_hold_sl, sigmoid(stack(pr, hold)))["wlogloss"]
        if m < best:
            best, best_state = m, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"ep {ep} holdout wlogloss {m:.4f} (best {best:.4f})", flush=True)
    model.load_state_dict(best_state)
    torch.save({"model": best_state, "in_dim": in_dim, "hidden": args.hidden}, os.path.join(args.out, "seq_best.pt"))
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", default=None, metavar="SEQ_CKPT",
                    help="skip training: load this seq_best.pt, then fit thresholds/calibration and report")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for 95%% CIs (0 = skip)")
    ap.add_argument("--meta", default=None, help="metadata.csv: enables the stage-1 prior-shift calibration check")
    ap.add_argument("--neg-ratio", type=float, default=1.5, help="stage-1 --neg-ratio (for the prior-shift check)")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("loading stage-1 features...", flush=True)
    va = load_feats(os.path.join(args.feats_dir, "feats_val.npz"))
    te = load_feats(os.path.join(args.feats_dir, "feats_test.npz"))
    # val buckets are 70-84: hold out patients in buckets 82-84 for model selection
    hold = [s for s, p in zip(va["series_ids"], va["patient_ids"]) if patient_bucket(p) >= 82]
    if len(hold) < max(2, len(va["series_ids"]) // 20):   # tiny/odd val split: take the last ~15%
        hold = va["series_ids"][-max(2, len(va["series_ids"]) // 7):]
    hold_set = set(hold)
    fit = [s for s in va["series_ids"] if s not in hold_set]
    print(f"stage2 fit {len(fit)} series, holdout {len(hold)}, test {len(te['series_ids'])}", flush=True)

    mk = lambda d, ids, sh: DataLoader(SeriesFeatureDataset(d["feats"], d["logits"], d["labels"], ids),
                                       batch_size=args.bs, shuffle=sh, collate_fn=pad_collate)
    fit_dl, hold_dl, test_dl = mk(va, fit, True), mk(va, hold, False), mk(te, te["series_ids"], False)

    in_dim = next(iter(va["feats"].values())).shape[1]
    y_hold_sl = stack(va["labels"], hold)
    base_hold = summarize(y_hold_sl, sigmoid(stack(va["logits"], hold)))["wlogloss"]
    print(f"holdout stage1 wlogloss {base_hold:.4f}", flush=True)
    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=device, weights_only=False)
        model = SeqModel(ck["in_dim"], hidden=ck["hidden"]).to(device)
        model.load_state_dict(ck["model"])
        m = summarize(y_hold_sl, sigmoid(stack(run_predict(model, hold_dl, device), hold)))["wlogloss"]
        print(f"eval-only: loaded {args.eval_only}; holdout wlogloss {m:.4f}", flush=True)
    else:
        model = train(args, in_dim, fit_dl, hold_dl, hold, y_hold_sl, device)

    # ---------------- decisions + calibration, fitted on held-out data only
    pat = dict(zip(va["series_ids"], va["patient_ids"])) | dict(zip(te["series_ids"], te["patient_ids"]))
    hold_pred = sig_dict(run_predict(model, hold_dl, device))
    y_hold, p_hold = stack(va["labels"], hold), stack(hold_pred, hold)
    g_hold = np.concatenate([[pat[s]] * len(va["labels"][s]) for s in hold])
    cal = fit_calibration(y_hold, p_hold, g_hold)
    save_calibration(cal, os.path.join(args.out, "calibration.json"))
    print(f"calibration: {cal['method']} (holdout cross-fit wlogloss {cal['wlogloss_raw']:.4f} -> "
          f"{cal['wlogloss_cv']:.4f})", flush=True)
    hold_cal = {s: calibrate(v, cal) for s, v in hold_pred.items()}
    th = fit_operating_points(y_hold, stack(hold_cal, hold),
                              series_max(va["labels"], hold), series_max(hold_cal, hold))
    # stage 1 never trained on any val slice, so its thresholds can use the whole val split
    all_va = va["series_ids"]
    p1_va = sig_dict(va["logits"])
    th["stage1"] = fit_operating_points(stack(va["labels"], all_va), stack(p1_va, all_va),
                                        series_max(va["labels"], all_va), series_max(p1_va, all_va))
    save_thresholds(th, os.path.join(args.out, "thresholds.json"))
    print("thresholds (slice, f1):", dict(zip(LABELS, th["slice"]["f1"])), flush=True)

    # ---------------- final test report (the only time the test split is used)
    print(f"test report (bootstrap {args.n_boot} resamples per stage, a few minutes)...", flush=True)
    ids = te["series_ids"]
    p1 = sig_dict(te["logits"])
    p2_raw = sig_dict(run_predict(model, test_dl, device))
    p2 = {s: calibrate(v, cal) for s, v in p2_raw.items()}
    report = {"stage1": full_report(te["labels"], p1, ids, pat, th["stage1"], args.n_boot),
              "stage2": full_report(te["labels"], p2, ids, pat, th, args.n_boot),
              "stage2_uncalibrated_wlogloss": summarize(stack(te["labels"], ids), stack(p2_raw, ids))["wlogloss"],
              "calibration_method": cal["method"],
              "n_test_slices": int(sum(len(te["labels"][s]) for s in ids))}
    y = stack(te["labels"], ids)
    curves = {"stage 1": stack(p1, ids), "stage 1+2": stack(p2, ids)}
    if args.meta:
        meta = pd.read_csv(args.meta, usecols=["split", *LABELS])
        rates = balanced_train_rates(meta.loc[meta.split == "train", LABELS].values, args.neg_ratio)
        true_rates = meta.loc[meta.split == "train", LABELS].values.mean(0)
        p1_ps = prior_shift(stack(p1, ids), rates, true_rates)
        curves["stage 1 prior-shift"] = p1_ps
        from .calibration import calibration_report
        report["stage1_prior_shift"] = {"train_rates": rates.tolist(), "true_rates": true_rates.tolist(),
                                        "wlogloss": summarize(y, p1_ps)["wlogloss"],
                                        "calibration": calibration_report(y, p1_ps)}
    reliability_plot(y, curves, os.path.join(args.out, "reliability_test.png"))
    for k in ("stage1", "stage2"):
        print(f"== {k}\n{headline(report[k])}", flush=True)
    with open(os.path.join(args.out, "test_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    rows = []
    for s in ids:
        for k, stem in enumerate(te["stems"][s]):
            rows.append([pat[s], s, stem, *te["labels"][s][k], *p1[s][k], *p2[s][k]])
    cols = (["patient_id", "series_id", "stem"] + LABELS + [f"p1_{c}" for c in LABELS] + [f"p2_{c}" for c in LABELS])
    pd.DataFrame(rows, columns=cols).to_csv(os.path.join(args.out, "test_predictions.csv"), index=False)


if __name__ == "__main__":
    main()
