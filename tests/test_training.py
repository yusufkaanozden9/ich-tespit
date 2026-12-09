import pytest
"""Tiny end-to-end runs on CPU: train -> resume -> extract -> stage 2."""
import json
import os

import numpy as np
import pandas as pd
import torch

from ich import extract, train_seq, train_slice


def _args(root, meta, out, extra=()):
    return ["--data-root", root, "--meta", meta, "--out", out, "--backbone", "resnet18", "--pretrained", "0",
            "--img-size", "32", "--bs", "4", "--workers", "0", "--neg-ratio", "0", "--ema", "0.9", *extra]


def test_train_resume_extract_seq(image_dir, tmp_path):
    root, df = image_dir
    meta = str(tmp_path / "meta.csv"); df.to_csv(meta, index=False)
    out = str(tmp_path / "s1")

    # interrupted after 1 step, then resumed to finish 2 epochs
    train_slice.main(_args(root, meta, out, ["--epochs", "2", "--max-steps", "1"]))
    ck = torch.load(os.path.join(out, "last.pt"), weights_only=False)
    assert ck["global_step"] == 1
    train_slice.main(_args(root, meta, out, ["--epochs", "2"]))
    ck = torch.load(os.path.join(out, "last.pt"), weights_only=False)
    assert ck["epoch"] == 2 and ck["global_step"] == 1 + 2   # 10 train slices / bs 4 = 2 steps/epoch
    assert os.path.exists(os.path.join(out, "best.pt"))
    logs = [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]
    assert all(np.isfinite(l["wlogloss"]) for l in logs)

    extract.main(["--data-root", root, "--meta", meta, "--ckpt", os.path.join(out, "best.pt"),
                  "--out", out, "--workers", "0", "--bs", "3"])
    f = extract.load_feats(os.path.join(out, "feats_val.npz"))
    assert f["series_ids"] == ["S2"] and f["feats"]["S2"].shape[0] == 5 and f["logits"]["S2"].shape == (5, 6)


def test_train_seq_reports(tmp_path):
    rng = np.random.default_rng(0)

    def fake(split, n_series):
        ids, pids, stems, F_, L, Y, off = [], [], [], [], [], [], [0]
        for i in range(n_series):
            n = int(rng.integers(5, 9))
            y = np.zeros((n, 6), np.int8)
            if i % 2:
                y[2:4, 0] = 1; y[2:4, 3] = 1
            ids.append(f"{split}{i}"); pids.append(f"P{split}{i}")
            stems += [f"IM{k:06d}" for k in range(n)]
            F_.append(rng.normal(size=(n, 16)) + y[:, :1] * 2); L.append(y * 4.0 - 2 + rng.normal(size=(n, 6)))
            Y.append(y); off.append(off[-1] + n)
        np.savez(tmp_path / f"feats_{split}.npz", series_ids=np.array(ids), patient_ids=np.array(pids),
                 offsets=np.array(off), stems=np.array(stems), feats=np.concatenate(F_).astype(np.float16),
                 logits=np.concatenate(L).astype(np.float32), labels=np.concatenate(Y))
    fake("val", 40); fake("test", 10)
    out = tmp_path / "s2"
    train_seq.main(["--feats-dir", str(tmp_path), "--out", str(out), "--epochs", "3", "--hidden", "16",
                    "--n-boot", "20"])
    rep = json.load(open(out / "test_report.json"))
    assert set(rep) >= {"stage1", "stage2"} and np.isfinite(rep["stage2"]["wlogloss"])
    for k in ("multilabel", "series_multilabel", "confusion", "calibration", "ci95", "ap", "series_auc_any"):
        assert k in rep["stage2"], k
    assert rep["stage2"]["multilabel"]["f1"]["per_class"]["intraventricular"]["n_pos"] > 0
    th = json.load(open(out / "thresholds.json"))
    assert len(th["slice"]["f1"]) == 6 and len(th["stage1"]["series"]["sens"]) == 6
    assert json.load(open(out / "calibration.json"))["method"] in ("platt", "none")
    assert (out / "reliability_test.png").exists()
    pred = pd.read_csv(out / "test_predictions.csv")
    assert "patient_id" in pred.columns


def test_train_seq_eval_only_reuses_checkpoint(tmp_path):
    test_train_seq_reports(tmp_path)
    out2 = tmp_path / "s2_eval"
    meta = pd.DataFrame({"split": ["train"] * 10 + ["val"] * 2, **{l: [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1]
                                                                   for l in ["any", "intraventricular"]},
                         **{l: 0 for l in ["epidural", "intraparenchymal", "subarachnoid", "subdural"]}})
    meta.to_csv(tmp_path / "meta.csv", index=False)
    train_seq.main(["--feats-dir", str(tmp_path), "--out", str(out2), "--n-boot", "0",
                    "--eval-only", str(tmp_path / "s2" / "seq_best.pt"), "--meta", str(tmp_path / "meta.csv")])
    a = json.load(open(tmp_path / "s2" / "test_report.json"))["stage2"]["wlogloss"]
    b = json.load(open(out2 / "test_report.json"))["stage2"]["wlogloss"]
    assert a == pytest.approx(b, rel=1e-5) and not (out2 / "seq_best.pt").exists()
    rep = json.load(open(out2 / "test_report.json"))
    assert "stage1_prior_shift" in rep and (out2 / "reliability_test.png").exists()


def test_train_v2_flags_and_early_stop(image_dir, tmp_path):
    root, df = image_dir
    meta = str(tmp_path / "meta.csv"); df.to_csv(meta, index=False)
    out = str(tmp_path / "s1")
    flags = ["--drop-path", "0.2", "--class-oversample", "epidural:3", "--loss", "asl", "--early-stop", "1"]
    train_slice.main(_args(root, meta, out, ["--epochs", "6", *flags]))
    ck = torch.load(os.path.join(out, "last.pt"), weights_only=False)
    log = [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]
    assert "ap_epidural" in log[0]
    assert ck["epoch"] == len(log) and "bad_epochs" in ck
    if len(log) < 6:                       # stopped early: rerunning must not train further
        assert ck["bad_epochs"] >= 1
        train_slice.main(_args(root, meta, out, ["--epochs", "6", *flags]))
        assert len(open(os.path.join(out, "log.jsonl")).readlines()) == len(log)
    # best.pt from a drop-path model loads into the plain model used by extract/inference
    from ich.model import SliceModel
    best = torch.load(os.path.join(out, "best.pt"), weights_only=False)
    SliceModel("resnet18", in_chans=best["in_chans"], pretrained=False).load_state_dict(best["model"])
