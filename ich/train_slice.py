"""Stage 1: train the 2.5D slice classifier. Survives Colab disconnects.

Everything needed to continue is in <out>/last.pt (written every --ckpt-minutes
and at each epoch end). Rerun the same command and it picks up where it stopped,
mid-epoch included. Put --out on Google Drive.

    python -m ich.train_slice --data-root /content/data/images \
        --meta /content/data/metadata.csv --out /content/drive/MyDrive/ich/stage1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .augment import gpu_augment
from .config import LABEL_WEIGHTS, LABELS
from .dataset import SliceDataset, epoch_indices, filter_available, parse_oversample
from .metrics import summarize
from sklearn.metrics import average_precision_score
from .model import SliceModel, weighted_asl, weighted_bce


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--backbone", default="tf_efficientnetv2_s.in21k_ft_in1k")
    p.add_argument("--pretrained", type=int, default=1)
    p.add_argument("--context", type=int, default=1, help="neighbour slices on each side")
    p.add_argument("--img-size", type=int, default=384)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--neg-ratio", type=float, default=1.5, help="negatives per positive per epoch; 0 = all")
    p.add_argument("--val-max-series", type=int, default=0, help="limit val series during training (0 = all)")
    p.add_argument("--ema", type=float, default=0.999, help="0 disables EMA")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    p.add_argument("--ckpt-minutes", type=float, default=15)
    p.add_argument("--seed", type=int, default=42)
    # regularisation / rare-class options (defaults = the v1 run)
    p.add_argument("--drop-path", type=float, default=0.0, help="stochastic depth rate in the backbone")
    p.add_argument("--class-oversample", default="", help='e.g. "epidural:3": that subtype\'s slices k x per epoch')
    p.add_argument("--loss", choices=["bce", "asl"], default="bce")
    p.add_argument("--mask-outside", type=float, default=0.0,
                   help="probability of blanking everything outside the skull in a training sample")
    p.add_argument("--early-stop", type=int, default=0, help="stop after N epochs without val improvement (0 = off)")
    p.add_argument("--max-steps", type=int, default=0, help="debug: stop after N steps")
    p.add_argument("--limit-series", type=int, default=0, help="debug: use N series per split")
    return p.parse_args(argv)


def load_splits(args):
    meta = pd.read_csv(args.meta)
    meta = filter_available(meta, args.data_root)
    tr = meta[meta.split == "train"]
    va = meta[meta.split == "val"]
    if args.limit_series:
        keep = lambda d: d[d.series_id.isin(d.series_id.drop_duplicates().iloc[:args.limit_series])]
        tr, va = keep(tr), keep(va)
    if args.val_max_series:
        ids = va.series_id.drop_duplicates().sample(frac=1, random_state=0).iloc[:args.val_max_series]
        va = va[va.series_id.isin(ids)]
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def prep_batch(x, device, img_size, train: bool):
    x = x.to(device, non_blocking=True).float().div_(255.0)
    if x.shape[-1] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    if train:
        x = gpu_augment(x)
    return (x - 0.45) / 0.25


@torch.no_grad()
def predict(model, loader, device, img_size, amp: bool, return_features=False):
    model.eval()
    probs, feats = [], []
    for x, _ in loader:
        x = prep_batch(x, device, img_size, train=False)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits, f = model(x, return_features=True)
        probs.append(logits.float().cpu())
        if return_features:
            feats.append(f.float().cpu())
    logits = torch.cat(probs).numpy()
    return (logits, torch.cat(feats).numpy()) if return_features else logits


def per_class_ap(y, p) -> dict:
    return {k: float(average_precision_score(y[:, j], p[:, j])) if 0 < y[:, j].sum() < len(y) else float("nan")
            for j, k in enumerate(LABELS)}


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def main(argv=None):
    args = get_args(argv)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    tr_df, va_df = load_splits(args)
    print(f"train slices {len(tr_df)} (pos {int(tr_df['any'].sum())}), val slices {len(va_df)}", flush=True)
    tr_ds = SliceDataset(tr_df, args.data_root, args.context, mask_outside=args.mask_outside)
    va_ds = SliceDataset(va_df, args.data_root, args.context)
    in_chans = 3 * (2 * args.context + 1)

    model = SliceModel(args.backbone, in_chans=in_chans, pretrained=bool(args.pretrained),
                       drop_path=args.drop_path).to(device)
    oversample = parse_oversample(args.class_oversample)
    loss_fn = weighted_asl if args.loss == "asl" else weighted_bce
    ema = None
    if args.ema > 0:
        from timm.utils import ModelEmaV3
        ema = ModelEmaV3(model, decay=args.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scaler = torch.amp.GradScaler(enabled=amp)
    weights = torch.tensor(LABEL_WEIGHTS, device=device)

    steps_per_epoch = len(epoch_indices(tr_df, args.neg_ratio, args.seed, 0, oversample)) // args.bs
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(args.warmup_frac * total_steps))

    # ---------------- resume
    start_epoch, start_step, global_step, best, bad = 0, 0, 0, float("inf"), 0
    last = os.path.join(args.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        if ema is not None and ck.get("ema") is not None:
            ema.module.load_state_dict(ck["ema"])
        start_epoch, start_step, global_step, best = ck["epoch"], ck["step"], ck["global_step"], ck["best"]
        bad = ck.get("bad_epochs", 0)
        print(f"resumed: epoch {start_epoch} step {start_step} best {best:.4f}", flush=True)

    def save(epoch, step, path=last):
        tmp = path + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "ema": ema.module.state_dict() if ema is not None else None,
                    "epoch": epoch, "step": step, "global_step": global_step, "best": best, "bad_epochs": bad,
                    "args": vars(args)}, tmp)
        os.replace(tmp, path)

    va_loader = DataLoader(va_ds, batch_size=args.bs * 2, shuffle=False, num_workers=args.workers,
                           pin_memory=amp, persistent_workers=False)
    log_path = os.path.join(args.out, "log.jsonl")

    for epoch in range(start_epoch, args.epochs):
        if args.early_stop and bad >= args.early_stop:
            print(f"early stop: no val improvement for {bad} epochs", flush=True)
            break
        idx = epoch_indices(tr_df, args.neg_ratio, args.seed, epoch, oversample)[: steps_per_epoch * args.bs]
        skip = start_step * args.bs if epoch == start_epoch else 0
        loader = DataLoader(Subset(tr_ds, idx[skip:]), batch_size=args.bs, shuffle=False,
                            num_workers=args.workers, pin_memory=amp, drop_last=True,
                            persistent_workers=False, prefetch_factor=4 if args.workers else None)
        model.train()
        step = start_step if epoch == start_epoch else 0
        t_ck = t0 = time.time(); run_loss = 0.0; n_loss = 0
        for x, y in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(global_step, total_steps, args.lr, warmup)
            x = prep_batch(x, device, args.img_size, train=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y, weights)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            if ema is not None:
                ema.update(model, step=global_step)
            step += 1; global_step += 1
            run_loss += loss.item(); n_loss += 1
            if step % 100 == 0:
                rate = 100 * args.bs / (time.time() - t0); t0 = time.time()
                print(f"ep {epoch} step {step}/{steps_per_epoch} loss {run_loss / n_loss:.4f} "
                      f"lr {opt.param_groups[0]['lr']:.2e} {rate:.0f} img/s", flush=True)
                run_loss = 0.0; n_loss = 0
            if time.time() - t_ck > args.ckpt_minutes * 60:
                save(epoch, step); t_ck = time.time()
            if args.max_steps and global_step >= args.max_steps:
                break
        start_step = 0

        # ---------------- validate (EMA weights if enabled)
        eval_model = ema.module if ema is not None else model
        logits = predict(eval_model, va_loader, device, args.img_size, amp)
        probs = 1 / (1 + np.exp(-np.clip(logits, -60, 60)))
        m = summarize(va_ds.y, probs)
        m.update({f"ap_{k}": v for k, v in per_class_ap(va_ds.y, probs).items()})
        m.update(epoch=epoch, global_step=global_step)
        print("VAL", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(m) + "\n")
        bad += 1
        if m["wlogloss"] < best:
            best, bad = m["wlogloss"], 0
            torch.save({"model": eval_model.state_dict(), "args": vars(args), "val": m, "in_chans": in_chans},
                       os.path.join(args.out, "best.pt"))
            print(f"new best {best:.4f} -> best.pt", flush=True)
        save(epoch + 1, 0)
        if args.max_steps and global_step >= args.max_steps:
            break
    print("finished; best val wlogloss", best, flush=True)


if __name__ == "__main__":
    main()
