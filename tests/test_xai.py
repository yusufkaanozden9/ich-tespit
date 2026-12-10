"""Grad-CAM variants and the faithfulness checks in ich/xai.py."""
import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from ich import xai
from ich.config import LABELS
from ich.inference import Predictor
from ich.model import SeqModel, SliceModel
from ich.windowing import preprocess_series
from tests.conftest import fake_ct


def _imgs(n=5, size=128):
    hus = [s.astype(np.float32) - 1024 for s in fake_ct(np.random.default_rng(0), n=n, size=size)]
    return preprocess_series(hus, size=64)


def test_region_masks_find_brain_inside_skull():
    img = _imgs()[2]
    m = xai.region_masks(img)
    h, w = m["intracranial"].shape
    assert m["intracranial"][h // 2, w // 2]                    # centre = brain
    assert not m["intracranial"][0, 0] and m["outside"][0, 0]   # corner = air
    assert m["bone"].any() and not (m["bone"] & m["intracranial"]).any()
    cam = m["intracranial"].astype(float)
    e = xai.energy_fractions(cam, m)
    assert e["intracranial"] == pytest.approx(1.0) and e["outside"] == 0.0
    assert xai.energy_fractions((~m["intracranial"]).astype(float), m)["intracranial"] == 0.0


def test_open_skull_slice_is_skipped():
    img = np.zeros((64, 64, 3), np.uint8)                       # nothing enclosed
    assert xai.energy_fractions(np.ones((64, 64)), xai.region_masks(img)) is None


def test_cam_similarity():
    a = np.random.default_rng(0).random((32, 32))
    assert xai.cam_similarity(a, a) == pytest.approx(1.0)
    assert xai.cam_similarity(a, -a) == pytest.approx(-1.0)
    assert np.isnan(xai.cam_similarity(a, np.zeros_like(a)))


def _predictor(tmp_path):
    s1 = SliceModel("resnet18", in_chans=9, pretrained=False)
    torch.save({"model": s1.state_dict(), "in_chans": 9,
                "args": {"backbone": "resnet18", "context": 1, "img_size": 64}}, tmp_path / "best.pt")
    return Predictor(str(tmp_path / "best.pt"), device="cpu")


@pytest.mark.parametrize("layer,method", [("last", "gradcam"), ("mid", "gradcam"), ("last", "hirescam")])
def test_gradcam_variants(tmp_path, layer, method):
    pr = _predictor(tmp_path)
    x = pr.model_inputs(_imgs())[2]
    cam = pr.gradcam(x, 3, layer=layer, method=method)
    assert cam.shape == (64, 64) and cam.min() >= 0 and cam.max() <= 1


def test_randomized_copy_changes_weights_not_original(tmp_path):
    pr = _predictor(tmp_path)
    before = {k: v.clone() for k, v in pr.s1.state_dict().items()}
    r = xai.randomized_copy(pr.s1)
    assert all(torch.equal(before[k], v) for k, v in pr.s1.state_dict().items())
    assert not torch.equal(r.head.weight, pr.s1.head.weight)
    assert torch.equal(r.backbone.conv1.weight, pr.s1.backbone.conv1.weight)    # early layers kept


def test_to_display_inverts_training_order(tmp_path):
    pr = _predictor(tmp_path)
    imgs = _imgs()
    x = pr.model_inputs(imgs)[2].numpy()
    assert np.array_equal(xai.to_display(x), imgs[2])


def _write_split(tmp_path, n_series=4):
    """Stored JPEGs + metadata + a test_predictions.csv covering every example category."""
    root = tmp_path / "images"
    rows, preds = [], []
    rng = np.random.default_rng(0)
    for si in range(n_series):
        sid = f"S{si}"
        os.makedirs(root / sid)
        for k, im in enumerate(_imgs(n=5)):
            stem = f"IM{k:06d}"
            ok, enc = cv2.imencode(".jpg", im); (root / sid / f"{stem}.jpg").write_bytes(enc.tobytes())
            y = [0] * 6
            if k == 2:
                y = [1, int(si == 0), 1, 0, 0, int(si != 0)]
            p = list(np.clip(np.array(y) * 0.8 + rng.random(6) * 0.15, 0, 1))
            if si == 0 and k == 2:
                p[1], p[5] = 0.05, 0.9                                   # epidural called subdural
            if si == 1 and k == 1:
                p[0] = 0.9                                               # false alarm
            if si == 2 and k == 2:
                p = [0.05] * 6                                           # missed bleed
            rows.append([f"P{si}", sid, stem, k, 5, "test", *y])
            preds.append([f"P{si}", sid, stem, *y, *p, *p])
    meta = pd.DataFrame(rows, columns=["patient_id", "series_id", "stem", "rank", "n_slices", "split", *LABELS])
    cols = ["patient_id", "series_id", "stem", *LABELS, *[f"p1_{l}" for l in LABELS], *[f"p2_{l}" for l in LABELS]]
    return str(root), meta, pd.DataFrame(preds, columns=cols)


def test_pick_examples_categories(tmp_path):
    _, _, preds = _write_split(tmp_path)
    cats = {e["category"] for e in xai.pick_examples(preds, [0.5] * 6)}
    assert {"multi-type, some missed", "bleed missed", "epidural called subdural", "false alarm"} <= cats


def test_xai_cli_end_to_end(tmp_path):
    root, meta, preds = _write_split(tmp_path)
    meta.to_csv(tmp_path / "meta.csv", index=False)
    s2dir = tmp_path / "s2"; os.makedirs(s2dir)
    preds.to_csv(s2dir / "test_predictions.csv", index=False)
    pr = _predictor(tmp_path)
    torch.save({"model": SeqModel(pr.s1.feat_dim, hidden=8).state_dict(), "in_dim": pr.s1.feat_dim, "hidden": 8},
               s2dir / "seq_best.pt")
    xai.main(["--data-root", root, "--meta", str(tmp_path / "meta.csv"), "--stage1", str(tmp_path / "best.pt"),
              "--stage2-dir", str(s2dir), "--out", str(tmp_path / "xai"), "--n-per-type", "10", "--n-random", "3",
              "--device", "cpu"])
    rep = json.load(open(tmp_path / "xai" / "xai_report.json"))
    assert rep["n_slices"] == 4 and rep["randomization_spearman"]["n"] >= 1
    assert "subdural" in rep["energy_by_true_type"]
    e = rep["energy_by_true_type"]["subdural"]
    assert sum(e[r]["mean"] for r in ("intracranial", "bone", "outside")) == pytest.approx(1.0, abs=1e-6)
    assert e["area_intracranial"]["mean"] > 0 and e["lift_intracranial"]["n"] == e["intracranial"]["n"]
    assert (tmp_path / "xai" / "example_grid.png").exists()


def test_sample_rows_stratified():
    import pandas as pd
    from ich.config import LABELS
    y = np.zeros((1000, 6), int)
    y[:600, 0] = 1; y[:5, 1] = 1; y[5:600, 5] = 1
    preds = pd.DataFrame(y, columns=LABELS)
    rows = xai.sample_rows(preds, 50, seed=1)
    assert set(range(5)) <= set(rows)                  # every rare-type slice kept
    assert len(rows) == 55 and (preds["any"].values[rows] == 1).all()
