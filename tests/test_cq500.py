"""CQ500 external validation: labels, series choice, resumable run, report."""
import os
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch

from ich import cq500
from ich.config import LABELS
from ich.inference import Predictor
from ich.model import SeqModel, SliceModel
from tests.conftest import fake_ct
from tests.test_inference import _write_dicoms


def _reads(rows):
    """rows: name -> dict of read column -> (r1, r2, r3)."""
    cols = ["ICH", "IPH", "IVH", "SDH", "EDH", "SAH", "Fracture", "CalvarialFracture"]
    out = []
    for name, v in rows.items():
        r = {"name": name, "Category": "B1"}   # header as in the real reads.csv
        for i in (1, 2, 3):
            for c in cols:
                r[f"R{i}:{c}"] = v.get(c, (0, 0, 0))[i - 1]
        out.append(r)
    return pd.DataFrame(out)


def test_majority_labels():
    lab = cq500.majority_labels(_reads({"A": {"ICH": (1, 1, 0), "EDH": (1, 0, 0)}, "B": {"ICH": (0, 1, 1)}}))
    assert lab.loc["A", "any"] == 1 and lab.loc["A", "epidural"] == 0 and lab.loc["B", "any"] == 1


def test_pick_series_prefers_soft_5mm():
    c = [{"key": "thin", "n": 250, "thickness": 0.625, "desc": "CT PLAIN THIN"},
         {"key": "bone", "n": 32, "thickness": 5.0, "desc": "CT 5mm BONE"},
         {"key": "plain", "n": 32, "thickness": 5.0, "desc": "CT 5mm"},
         {"key": "scout", "n": 2, "thickness": 5.0, "desc": "SCOUT"}]
    assert cq500.pick_series(c)["key"] == "plain"
    assert cq500.pick_series(c[:2])["key"] == "thin"
    assert cq500.pick_series([c[1], c[3]]) is None


def _make_zip(tmp_path, name, rng):
    root = tmp_path / "src" / name / "Unknown Study"
    for folder, n, th, desc in (("CT 5mm", 16, "5", "CT 5mm"), ("CT BONE", 16, "5", "BONE"), ("CT THIN", 18, "0.625", "THIN")):
        d = root / folder; os.makedirs(d)
        _write_dicoms(d, fake_ct(rng, n=n, size=64), zs=[float(k) for k in range(n)],
                      extra={"SliceThickness": th, "SeriesDescription": desc})
    zp = tmp_path / "srv" / f"{name}.zip"
    os.makedirs(zp.parent, exist_ok=True)
    with zipfile.ZipFile(zp, "w") as z:
        for d, _, files in os.walk(tmp_path / "src" / name):
            for f in files:
                z.write(os.path.join(d, f), os.path.relpath(os.path.join(d, f), tmp_path / "src"))
    return zp


def test_run_resume_and_report(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    for i in range(3):
        _make_zip(tmp_path, f"CQ500-CT-{i}", rng)
    (tmp_path / "srv" / "CQ500-CT-3.zip").write_bytes(b"not a zip")
    srv = tmp_path / "srv"

    def fake_download(name, dest, base=None, retries=3):
        import shutil
        return shutil.copy(srv / name, os.path.join(dest, name))
    monkeypatch.setattr(cq500, "download", fake_download)

    s1 = SliceModel("resnet18", in_chans=9, pretrained=False)
    torch.save({"model": s1.state_dict(), "in_chans": 9,
                "args": {"backbone": "resnet18", "context": 1, "img_size": 64}}, tmp_path / "best.pt")
    torch.save({"model": SeqModel(s1.feat_dim, hidden=8).state_dict(), "in_dim": s1.feat_dim, "hidden": 8},
               tmp_path / "seq.pt")
    pr = Predictor(str(tmp_path / "best.pt"), str(tmp_path / "seq.pt"), device="cpu")
    out, work = str(tmp_path / "out"), str(tmp_path / "work")
    cq500.run(pr, out, work, limit=2, prefetch=2)
    pred = cq500.run(pr, out, work, limit=4, prefetch=2)          # resumes: only scans 2 and 3 are new
    assert list(pred["name"]) == [f"CQ500-CT-{i}" for i in range(4)]
    assert (pred["series"].iloc[:3].str.endswith("CT 5mm")).all() and (pred["n_slices"].iloc[:3] == 16).all()
    assert pred["error"].notna().iloc[3] and pred["p_any"].isna().iloc[3]
    assert os.listdir(work) == []                                   # zips and extracted files removed

    labels = cq500.majority_labels(_reads({
        "CQ500-CT-0": {"ICH": (1, 1, 1), "SDH": (1, 1, 0)},
        "CQ500-CT-1": {"CalvarialFracture": (1, 1, 1)},
        "CQ500-CT-2": {}, "CQ500-CT-3": {"ICH": (1, 1, 1)}}))
    half = [0.5] * 6
    th = {"slice": {"f1": half, "sens": half}, "series": {"f1": half, "sens": half}}
    rep = cq500.report(pred, labels, th, n_boot=20)
    assert rep["n_scans"] == 3 and rep["n_failed"] == 1 and rep["failed"][0][0] == "CQ500-CT-3"
    assert set(rep["stage2"]["auc"]) == {"any", "subdural"} and "ci95" in rep["stage2"]
    assert "recall" in rep["stage2"]["at_rsna_thresholds"]["f1"]["any"]
    fr = rep["fracture_response"]
    assert fr["epidural"]["neg_for_type"]["n_fracture"] == 1 and fr["epidural"]["no_bleed"]["n"] == 2

    # a failed scan is retried on the next run; the report keeps its latest row
    (srv / "CQ500-CT-3.zip").write_bytes((srv / "CQ500-CT-2.zip").read_bytes())
    pred = cq500.run(pr, out, work, limit=4, prefetch=2)
    rep = cq500.report(pred, labels, th, n_boot=0)
    assert len(pred) == 5 and rep["n_scans"] == 4 and rep["n_failed"] == 0
