import os
import numpy as np
import torch

from ich.config import LABELS
from ich.inference import Predictor, load_dicom_series, stack_context
from ich.model import SeqModel, SliceModel
from tests.conftest import fake_ct


def _write_dicoms(tmp_path, slices, zs, extra=None):
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
    paths = []
    for k, (arr, z) in enumerate(zip(slices, zs)):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset(); ds.file_meta = meta
        ds.SOPClassUID = CTImageStorage; ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.Rows, ds.Columns = arr.shape
        ds.BitsAllocated = 16; ds.BitsStored = 16; ds.HighBit = 15; ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1; ds.PhotometricInterpretation = "MONOCHROME2"
        ds.RescaleSlope = 1; ds.RescaleIntercept = -1024
        ds.ImagePositionPatient = [0, 0, z]; ds.InstanceNumber = k + 1
        ds.PixelData = arr.tobytes()
        for k_, v_ in (extra or {}).items():
            setattr(ds, k_, v_)
        p = tmp_path / f"f{k}.dcm"
        ds.save_as(p, enforce_file_format=True)
        paths.append(str(p))
    return paths


def test_dicom_series_sorted_by_z(tmp_path):
    slices = fake_ct(np.random.default_rng(0), n=4, size=64)   # brain HU = 35 + k
    paths = _write_dicoms(tmp_path, slices, zs=[30.0, 10.0, 40.0, 20.0])
    hus, names = load_dicom_series(paths)
    brain = [float(np.median(h[28:36, 28:36])) for h in hus]
    assert np.allclose(brain, [36, 38, 35, 37], atol=3)        # z order 10,20,30,40 -> k = 1,3,0,2
    assert names[0].endswith("f1.dcm")


def test_stack_context_shape():
    imgs = [np.full((8, 8, 3), i, np.uint8) for i in range(3)]
    x = stack_context(imgs, 1)
    assert x.shape == (3, 9, 8, 8) and x[0, 0, 0, 0] == 0 and x[2, 8, 0, 0] == 2


def test_predictor_end_to_end(tmp_path):
    s1 = SliceModel("resnet18", in_chans=9, pretrained=False)
    torch.save({"model": s1.state_dict(), "in_chans": 9,
                "args": {"backbone": "resnet18", "context": 1, "img_size": 64}}, tmp_path / "best.pt")
    s2 = SeqModel(s1.feat_dim, hidden=16)
    torch.save({"model": s2.state_dict(), "in_dim": s1.feat_dim, "hidden": 16}, tmp_path / "seq.pt")
    pr = Predictor(str(tmp_path / "best.pt"), str(tmp_path / "seq.pt"), device="cpu")
    hus = [s.astype(np.float32) - 1024 for s in fake_ct(np.random.default_rng(0), n=5, size=96)]
    res = pr.predict_series(hus)
    assert res["p_final"].shape == (5, 6) and np.all((res["p_final"] >= 0) & (res["p_final"] <= 1))
    cam = pr.gradcam(res["inputs"][2], class_idx=0)
    assert cam.shape == res["inputs"].shape[-2:] and cam.min() >= 0 and cam.max() <= 1


def test_dicom_path_matches_training_channel_order(tmp_path):
    """Training reads the stored JPEGs through SliceDataset; the demo builds inputs from DICOM.
    Both must feed the model the same channel order."""
    import cv2
    from ich.dataset import SliceDataset
    import pandas as pd
    from ich.windowing import preprocess_series
    hus = [s.astype(np.float32) - 1024 for s in fake_ct(np.random.default_rng(1), n=3, size=96)]
    imgs = preprocess_series(hus, size=64)
    os.makedirs(tmp_path / "S")
    for k, im in enumerate(imgs):   # exactly how preprocess.py stores slices
        ok, enc = cv2.imencode(".png", im); (tmp_path / "S" / f"IM{k}.jpg").write_bytes(enc.tobytes())
    df = pd.DataFrame({"series_id": "S", "stem": [f"IM{k}" for k in range(3)], "rank": range(3),
                       **{l: 0 for l in LABELS}})
    x_train, _ = SliceDataset(df, str(tmp_path), context=1)[1]
    s1 = SliceModel("resnet18", in_chans=9, pretrained=False)
    torch.save({"model": s1.state_dict(), "in_chans": 9,
                "args": {"backbone": "resnet18", "context": 1, "img_size": 64}}, tmp_path / "best.pt")
    pr = Predictor(str(tmp_path / "best.pt"), device="cpu")
    x_demo = pr.model_inputs(imgs)[1]
    assert torch.equal(x_train, x_demo)


def test_predictor_uses_thresholds_and_calibration(tmp_path):
    import json
    s1 = SliceModel("resnet18", in_chans=9, pretrained=False)
    torch.save({"model": s1.state_dict(), "in_chans": 9,
                "args": {"backbone": "resnet18", "context": 1, "img_size": 64}}, tmp_path / "best.pt")
    s2 = SeqModel(s1.feat_dim, hidden=16)
    torch.save({"model": s2.state_dict(), "in_dim": s1.feat_dim, "hidden": 16}, tmp_path / "seq_best.pt")
    hus = [s.astype(np.float32) - 1024 for s in fake_ct(np.random.default_rng(0), n=4, size=96)]

    plain = Predictor(str(tmp_path / "best.pt"), str(tmp_path / "seq_best.pt"), device="cpu")
    assert not plain.has_tuned_thresholds
    r0 = plain.predict_series(hus)
    assert np.allclose(r0["p_final"], r0["p_raw"])

    zeros = {"slice": {"f1": [0.0] * 6, "sens": [0.0] * 6}, "series": {"f1": [0.0] * 6, "sens": [0.0] * 6}}
    th = {"labels": LABELS, **zeros, "stage1": {"labels": LABELS, **zeros}}
    (tmp_path / "thresholds.json").write_text(json.dumps(th))
    (tmp_path / "calibration.json").write_text(json.dumps(
        {"method": "platt", "params": [[1.0, 2.0]] * 6, "labels": LABELS}))
    tuned = Predictor(str(tmp_path / "best.pt"), str(tmp_path / "seq_best.pt"), device="cpu")
    r1 = tuned.predict_series(hus)
    assert tuned.has_tuned_thresholds and (r1["p_final"] > r1["p_raw"]).all()     # +2 logit shift
    d = tuned.decisions(r1["p_final"])
    assert d["slice"].all() and d["detected"] == LABELS                            # threshold 0 -> all
    only1 = Predictor(str(tmp_path / "best.pt"), device="cpu", thresholds=str(tmp_path / "thresholds.json"))
    assert only1.thresholds["slice"]["f1"] == [0.0] * 6 and only1.cal is None
