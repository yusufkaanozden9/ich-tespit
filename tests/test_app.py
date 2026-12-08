"""Smoke test of the demo's callbacks with a tiny model (no UI launched)."""
import json
import os
import sys

import numpy as np
import pytest
import torch

from ich.config import LABELS
from ich.model import SeqModel, SliceModel
from tests.conftest import fake_ct
from tests.test_inference import _write_dicoms

gr = pytest.importorskip("gradio")


def test_app_callbacks(tmp_path, monkeypatch):
    s1 = SliceModel("resnet18", in_chans=9, pretrained=False)
    torch.save({"model": s1.state_dict(), "in_chans": 9,
                "args": {"backbone": "resnet18", "context": 1, "img_size": 64}}, tmp_path / "best.pt")
    s2 = SeqModel(s1.feat_dim, hidden=16)
    torch.save({"model": s2.state_dict(), "in_dim": s1.feat_dim, "hidden": 16}, tmp_path / "seq_best.pt")
    thr = {"slice": {"f1": [0.0] + [0.99] * 4 + [0.0], "sens": [0.0] * 6},
           "series": {"f1": [0.0] + [0.99] * 4 + [0.0], "sens": [0.0] * 6}}
    (tmp_path / "thresholds.json").write_text(json.dumps({"labels": LABELS, **thr, "stage1": {"labels": LABELS, **thr}}))
    monkeypatch.setenv("ICH_STAGE1", str(tmp_path / "best.pt"))
    monkeypatch.setenv("ICH_STAGE2", str(tmp_path / "seq_best.pt"))
    monkeypatch.setenv("ICH_THRESHOLDS", str(tmp_path / "thresholds.json"))
    monkeypatch.setenv("ICH_CALIBRATION", str(tmp_path / "missing.json"))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    import app as demo_app
    monkeypatch.setattr(demo_app, "_optional", lambda name: os.environ.get(
        {"thresholds.json": "ICH_THRESHOLDS"}.get(name, "_none_")))
    demo_app.PRED = None

    slices = fake_ct(np.random.default_rng(0), n=4, size=96)
    paths = _write_dicoms(tmp_path, slices, zs=[0.0, 5.0, 10.0, 15.0])
    out = demo_app.analyze(paths, list(demo_app.MODES)[0])
    verdict, summary, fig, slider, cls, img, slice_probs, state = out
    assert "Subdural" in verdict and "Epidural" not in verdict        # only any + subdural thresholds are 0
    assert cls["choices"][0] == "Subdural" and cls["value"] == "Subdural"
    assert img.shape[-1] == 3 and set(slice_probs) == set(demo_app.NAMES.values())
    img2, _, _, cls2 = demo_app.on_slider(2, state)
    assert img2.shape == img.shape and cls2["value"] == "Subdural"
    img3, _ = demo_app.on_class("Intraventricular", 2, state)
    assert img3.shape == img.shape
