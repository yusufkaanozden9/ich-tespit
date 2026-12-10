import math

import cv2
import os
import tarfile

import numpy as np
import pandas as pd
import pytest
import torch

from ich import preprocess
from ich.config import LABELS
from ich.dataset import SliceDataset, epoch_indices, filter_available, pad_collate, SeriesFeatureDataset
from ich.meta import build_metadata, split_of
from ich.metrics import weighted_log_loss
from ich.model import SeqModel, SliceModel, weighted_bce
from ich.windowing import apply_window, preprocess_series, series_bbox, to_hu
from tests.conftest import fake_ct


# ------------------------------------------------------------ windowing
def test_apply_window_maps_range_to_0_255():
    hu = np.array([-100.0, 0.0, 40.0, 80.0, 500.0])
    out = apply_window(hu, 40, 80)
    assert out.tolist() == [0, 0, 127, 255, 255]


def test_bbox_ignores_holder_and_is_square():
    hus = [to_hu(s, 1.0, -1024.0) for s in fake_ct(np.random.default_rng(0), n=6, size=128, radius=30)]
    y0, y1, x0, x1 = series_bbox(hus)
    assert y1 - y0 == x1 - x0
    assert 55 <= y1 - y0 <= 80          # head diameter ~60 + margin, not the 128-wide holder
    assert abs((y0 + y1) / 2 - 64) < 4


def test_preprocess_series_shapes():
    hus = [to_hu(s, 1.0, -1024.0) for s in fake_ct(np.random.default_rng(1), n=3)]
    out = preprocess_series(hus, size=64)
    assert len(out) == 3 and all(o.shape == (64, 64, 3) and o.dtype == np.uint8 for o in out)


# ------------------------------------------------------------ meta / metrics
def test_build_metadata_orders_and_splits(source_tar):
    _, _, lc = source_tar
    df = build_metadata(str(lc))
    for _, g in df.groupby("series_id"):
        assert g["rank"].tolist() == list(range(len(g)))
        assert g["stem"].str.slice(2, 8).astype(int).is_monotonic_increasing
    assert df.groupby("patient_id")["split"].nunique().max() == 1
    assert split_of("ID_p0") == split_of("ID_p0")
    assert set(df.columns) >= set(LABELS)


def test_weighted_log_loss():
    y = np.array([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
    assert weighted_log_loss(y, y.astype(float)) < 1e-5
    assert math.isclose(weighted_log_loss(y, np.full(y.shape, 0.5)), math.log(2), rel_tol=1e-9)
    # only "any" wrong (p=0.5) on one row: weight 2 of total 7, averaged over 2 rows
    p = y.astype(float); p[0, 0] = 0.5
    assert math.isclose(weighted_log_loss(y, p), (2 * math.log(2) / 7) / 2, rel_tol=1e-4)


# ------------------------------------------------------------ preprocessing pipeline
def _shard_contents(d):
    got = {}
    for p in sorted(os.listdir(d)):
        with tarfile.open(os.path.join(d, p)) as tf:
            for m in tf:
                sid, f = m.name.split("/")
                got.setdefault(sid, []).append(f)
    return got


def _run(src, rc, tmp, extra):
    preprocess.main(["--source", str(src), "--rescale-csv", str(rc), "--state", str(tmp / "state.json"),
                     "--work-dir", str(tmp / "work"), "--out-dir", str(tmp / "out"), "--workers", "2", *extra])


def test_preprocess_end_to_end(source_tar, tmp_path):
    src, rc, _ = source_tar
    _run(src, rc, tmp_path, [])
    st = preprocess.load_state(str(tmp_path / "state.json"))
    assert st.done and st.n_series == 3 and st.n_slices == 5 + 6 + 7
    got = _shard_contents(tmp_path / "out")
    assert {k: len(v) for k, v in got.items()} == {"ID_se0": 5, "ID_se1": 6, "ID_se2": 7}


def test_preprocess_resume_has_no_gaps_or_duplicates(source_tar, tmp_path):
    src, rc, _ = source_tar
    _run(src, rc, tmp_path, ["--shard-mb", "0", "--limit-series", "1"])   # stops after series 0
    st = preprocess.load_state(str(tmp_path / "state.json"))
    assert not st.done and st.n_series == 1 and st.next_offset > 0
    _run(src, rc, tmp_path, ["--shard-mb", "0"])                          # resumes from offset
    got = _shard_contents(tmp_path / "out")
    assert sorted(got) == ["ID_se0", "ID_se1", "ID_se2"]
    assert all(len(v) == len(set(v)) for v in got.values())
    assert preprocess.load_state(str(tmp_path / "state.json")).n_slices == 18


def test_process_series_sorts_by_instance(source_tar):
    src, _, _ = source_tar
    with open(src, "rb") as f:
        sid, _, items = next(preprocess.iter_series(f, 0))
    _, files, errors = preprocess.process_series(sid, items, 1.0, -1024.0, size=64)
    assert not errors
    assert [s for s, _ in files] == sorted(s for s, _ in items)


# ------------------------------------------------------------ dataset
def test_slice_dataset_stacks_clamped_neighbours(image_dir):
    root, df = image_dir
    ds = SliceDataset(df, root, context=1)
    x, y = ds[0]                                  # S0 rank 0 -> slices [0, 0, 1]
    assert x.shape == (9, 32, 32) and x.dtype == torch.uint8
    means = [int(x[c].float().mean()) for c in (0, 3, 6)]
    assert [round(m / 10) for m in means] == [0, 0, 1]
    x, _ = ds[4]                                  # S0 rank 4 -> slices [3, 4, 4]
    assert [round(int(x[c].float().mean()) / 10) for c in (0, 3, 6)] == [3, 4, 4]


def test_filter_available_drops_missing_and_reranks(image_dir):
    root, df = image_dir
    os.remove(os.path.join(root, "S1", "IM000003.jpg"))
    out = filter_available(df, root)
    s1 = out[out.series_id == "S1"]
    assert len(s1) == 4 and s1["rank"].tolist() == [0, 1, 2, 3] and (s1.n_slices == 4).all()


def test_epoch_indices_balanced_and_deterministic(image_dir):
    _, df = image_dir
    a = epoch_indices(df, 1.0, 0, 3)
    assert np.array_equal(a, epoch_indices(df, 1.0, 0, 3))
    assert not np.array_equal(a, epoch_indices(df, 1.0, 0, 4)) or len(a) < 3
    pos = set(np.flatnonzero(df["any"].values))
    assert pos <= set(a) and len(a) == 2 * len(pos)
    assert len(epoch_indices(df, 0, 0, 0)) == len(df)


# ------------------------------------------------------------ models
def test_slice_model_forward():
    m = SliceModel("resnet18", in_chans=9, pretrained=False)
    logits, f = m(torch.randn(2, 9, 64, 64), return_features=True)
    assert logits.shape == (2, 6) and f.shape == (2, m.feat_dim)


def test_seq_model_starts_as_identity_and_respects_padding():
    torch.manual_seed(0)
    m = SeqModel(in_dim=8, hidden=16).eval()
    items = [(torch.randn(n, 8), torch.randn(n, 6), torch.zeros(n, 6), f"s{n}") for n in (3, 5)]
    F_, L, Y, M, ids = pad_collate(items)
    out = m(F_, L, M)
    assert torch.allclose(out, L)                 # zero-initialised correction
    torch.nn.init.normal_(m.out[1].weight)
    short = m(items[0][0][None], items[0][1][None], torch.ones(1, 3, dtype=torch.bool))
    assert torch.allclose(m(F_, L, M)[0, :3], short[0], atol=1e-5)  # padding doesn't leak in


def test_weighted_bce_mask():
    lg = torch.zeros(1, 2, 6); y = torch.zeros(1, 2, 6); w = torch.ones(6)
    y[0, 1] = 1; lg[0, 1] = -100   # padded position with a huge loss: must be ignored
    mask = torch.tensor([[1.0, 0.0]])
    assert math.isclose(weighted_bce(lg, y, w, mask).item(), math.log(2), rel_tol=1e-5)


def test_preprocess_recovers_from_broken_connection(source_tar, tmp_path, monkeypatch):
    """A mid-stream urllib3 ProtocolError must trigger a resume, not a crash."""
    import urllib3
    src, rc, _ = source_tar
    real_open = preprocess.open_stream
    calls = {"n": 0}

    class Breaking:
        def __init__(self, f, limit):
            self.f, self.left = f, limit
        def read(self, n=-1):
            if self.left <= 0:
                raise urllib3.exceptions.ProtocolError("Connection broken: IncompleteRead")
            n = self.left if n is None or n < 0 else min(n, self.left)
            b = self.f.read(n); self.left -= len(b); return b

    def flaky_open(source, offset):
        calls["n"] += 1
        f = real_open(source, offset)
        return Breaking(f, 60_000) if calls["n"] == 1 else f

    monkeypatch.setattr(preprocess, "open_stream", flaky_open)
    monkeypatch.setattr(preprocess.time, "sleep", lambda s: None)
    _run(src, rc, tmp_path, ["--shard-mb", "0"])
    st = preprocess.load_state(str(tmp_path / "state.json"))
    assert calls["n"] >= 2 and st.done and st.n_slices == 18
    got = _shard_contents(tmp_path / "out")
    assert {k: len(v) for k, v in got.items()} == {"ID_se0": 5, "ID_se1": 6, "ID_se2": 7}


def test_epoch_indices_oversample():
    import pandas as pd
    from ich.config import LABELS
    from ich.dataset import epoch_indices, parse_oversample
    rng = np.random.default_rng(0)
    y = np.zeros((200, 6), int)
    y[:40, 0] = 1; y[:5, 1] = 1; y[3:10, 4] = 1        # 5 epidural (3 of them also subarachnoid)
    df = pd.DataFrame(y, columns=LABELS)
    base = epoch_indices(df, 1.5, 7, 2)
    assert np.array_equal(base, epoch_indices(df, 1.5, 7, 2, {}))      # default = v1 sampler
    ov = epoch_indices(df, 1.5, 7, 2, parse_oversample("epidural:3, subarachnoid:2"))
    c = np.bincount(ov, minlength=200)
    assert (c[:5] == 3).all() and (c[5:10] == 2).all() and (c[10:40] == 1).all()
    assert np.array_equal(ov, epoch_indices(df, 1.5, 7, 2, {"epidural": 3, "subarachnoid": 2}))
    assert len(ov) == len(base) + 5 * 2 + 5
    with pytest.raises(ValueError):
        parse_oversample("any:2")


def test_weighted_asl():
    import torch
    from ich.model import weighted_asl, weighted_bce
    w = torch.ones(6)
    logits = torch.randn(64, 6, requires_grad=True)
    y = (torch.rand(64, 6) < 0.2).float()
    l = weighted_asl(logits, y, w)
    l.backward()
    assert torch.isfinite(l) and torch.isfinite(logits.grad).all()
    # gamma 0, no clip = plain BCE
    assert torch.allclose(weighted_asl(logits, y, w, 0.0, 0.0, 0.0), weighted_bce(logits, y, w), atol=1e-5)
    # easy negatives below the clip give no loss
    assert weighted_asl(torch.full((2, 6), -5.0), torch.zeros(2, 6), w).item() == 0.0


def test_mask_outside_skull_augmentation(tmp_path):
    from ich.dataset import inside_skull
    from ich.windowing import preprocess_series
    from tests.conftest import fake_ct
    hus = [s.astype(np.float32) - 1024 for s in fake_ct(np.random.default_rng(0), n=5, size=128)]
    imgs = preprocess_series(hus, size=64)
    os.makedirs(tmp_path / "S0")
    rows = []
    for r, im in enumerate(imgs):
        im = im.copy(); im[:3, :3] = 200                      # bright "scalp" blob outside the skull
        cv2.imwrite(str(tmp_path / "S0" / f"IM{r}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 100])
        rows.append(["P0", "S0", f"IM{r}", r, 5, "train", *[0] * 6])
    df = pd.DataFrame(rows, columns=["patient_id", "series_id", "stem", "rank", "n_slices", "split", *LABELS])
    plain = SliceDataset(df, str(tmp_path), 1)[2][0].numpy()
    masked = SliceDataset(df, str(tmp_path), 1, mask_outside=1.0)[2][0].numpy()
    assert plain[:, 0, 0].max() > 100 and masked[:, 0, 0].max() == 0          # outside blanked
    assert np.array_equal(plain[:, 32, 32], masked[:, 32, 32])                 # brain untouched
    assert inside_skull(np.zeros((64, 64), np.uint8)) is None                  # open ring: no mask
