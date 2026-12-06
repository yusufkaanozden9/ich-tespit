"""Stage 2: train the series-level GRU on stage-1 features, then report test results.

Stage 2 is trained on the *val* split, whose slices stage 1 never trained on
(training it on train-split features would teach it to trust over-confident
stage-1 outputs). A small part of val is held out for model selection. The
test split is touched once, at the end, for both stages.

    python -m ich.train_seq --feats-dir .../stage1 --out .../stage2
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
from .metrics import summarize
from .model import SeqModel, weighted_bce


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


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


def series_level(labels: dict, probs: dict, ids) -> dict:
    """Does the scan contain any bleed? label = max over slices, score = max prob."""
    from sklearn.metrics import roc_auc_score
    y = np.array([labels[s][:, 0].max() for s in ids])
    p = np.array([probs[s][:, 0].max() for s in ids])
    return {"series_auc_any": float(roc_auc_score(y, p)), "n_series": len(ids), "n_pos_series": int(y.sum())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    model = SeqModel(in_dim, hidden=args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    w = torch.tensor(LABEL_WEIGHTS, device=device)
    y_hold = stack(va["labels"], hold)
    best, best_state = float("inf"), None
    base_hold = summarize(y_hold, sigmoid(stack(va["logits"], hold)))["wlogloss"]
    print(f"holdout stage1 wlogloss {base_hold:.4f}", flush=True)

    for ep in range(args.epochs):
        model.train()
        for F_, L, Y, M, _ in fit_dl:
            F_, L, Y, M = F_.to(device), L.to(device), Y.to(device), M.to(device)
            F_ = F_ + 0.1 * torch.randn_like(F_)  # light feature noise against overfitting
            loss = weighted_bce(model(F_, L, M), Y, w, M.float())
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        pr = run_predict(model, hold_dl, device)
        m = summarize(y_hold, sigmoid(stack(pr, hold)))["wlogloss"]
        if m < best:
            best, best_state = m, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"ep {ep} holdout wlogloss {m:.4f} (best {best:.4f})", flush=True)

    model.load_state_dict(best_state)
    torch.save({"model": best_state, "in_dim": in_dim, "hidden": args.hidden}, os.path.join(args.out, "seq_best.pt"))

    # ---------------- final test report
    ids = te["series_ids"]
    y = stack(te["labels"], ids)
    p1 = {s: sigmoid(te["logits"][s]) for s in ids}
    p2 = {s: sigmoid(v) for s, v in run_predict(model, test_dl, device).items()}
    report = {"stage1": summarize(y, stack(p1, ids)) | series_level(te["labels"], p1, ids),
              "stage2": summarize(y, stack(p2, ids)) | series_level(te["labels"], p2, ids),
              "n_test_slices": int(len(y))}
    print(json.dumps(report, indent=2), flush=True)
    with open(os.path.join(args.out, "test_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    rows = []
    for s in ids:
        for k, stem in enumerate(te["stems"][s]):
            rows.append([s, stem, *te["labels"][s][k], *p1[s][k], *p2[s][k]])
    cols = (["series_id", "stem"] + LABELS + [f"p1_{c}" for c in LABELS] + [f"p2_{c}" for c in LABELS])
    pd.DataFrame(rows, columns=cols).to_csv(os.path.join(args.out, "test_predictions.csv"), index=False)


if __name__ == "__main__":
    main()
