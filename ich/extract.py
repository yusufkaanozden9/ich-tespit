"""Run the best stage-1 model over whole series and save per-slice features + logits.

Output <out>/feats_<split>.npz with:
  series_ids (n_series,), offsets (n_series + 1,)  -> slices of series i are rows offsets[i]:offsets[i+1]
  stems, feats (N, D) float16, logits (N, 6) float32, labels (N, 6) int8, patient_ids (n_series,)

    python -m ich.extract --data-root ... --meta ... --ckpt .../best.pt --out ... --splits val test
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import LABELS
from .dataset import SliceDataset, filter_available
from .model import SliceModel
from .train_slice import predict


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    p.add_argument("--limit-series", type=int, default=0)
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    targs = ck["args"]
    model = SliceModel(targs["backbone"], in_chans=ck["in_chans"], pretrained=False).to(device)
    model.load_state_dict(ck["model"])

    meta = filter_available(pd.read_csv(args.meta), args.data_root)
    for split in args.splits:
        df = meta[meta.split == split]
        if args.limit_series:
            df = df[df.series_id.isin(df.series_id.drop_duplicates().iloc[:args.limit_series])]
        df = df.sort_values(["series_id", "rank"]).reset_index(drop=True)
        ds = SliceDataset(df, args.data_root, targs["context"])
        dl = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=args.workers, pin_memory=amp)
        logits, feats = predict(model, dl, device, targs["img_size"], amp, return_features=True)
        sids = df.series_id.values
        starts = np.flatnonzero(np.r_[True, sids[1:] != sids[:-1]])
        offsets = np.r_[starts, len(df)]
        out = os.path.join(args.out, f"feats_{split}.npz")
        np.savez(out, series_ids=sids[starts], patient_ids=df.patient_id.values[starts], offsets=offsets,
                 stems=df.stem.values, feats=feats.astype(np.float16), logits=logits.astype(np.float32),
                 labels=df[LABELS].values.astype(np.int8))
        print(f"{split}: {len(starts)} series, {len(df)} slices -> {out}", flush=True)


def load_feats(path: str):
    """-> dict with per-series dicts feats/logits/labels/stems and id lists."""
    z = np.load(path, allow_pickle=True)
    off = z["offsets"]
    res = {"series_ids": list(z["series_ids"]), "patient_ids": list(z["patient_ids"]),
           "feats": {}, "logits": {}, "labels": {}, "stems": {}}
    # read each array once: z[key] re-reads the whole array from the file on every access,
    # so indexing it inside the loop is quadratic (minutes-to-hours on a Drive mount)
    arrs = {k: z[k] for k in ("feats", "logits", "labels", "stems")}
    for i, s in enumerate(res["series_ids"]):
        a, b = off[i], off[i + 1]
        for k, v in arrs.items():
            res[k][s] = v[a:b]
    return res


if __name__ == "__main__":
    main()
