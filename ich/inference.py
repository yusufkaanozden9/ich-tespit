"""Inference on a raw CT series (DICOM) + Grad-CAM. Used by the demo app."""
from __future__ import annotations

import os

import numpy as np
import torch

from .calibration import calibrate, load_calibration
from .config import LABELS
from .decision import decide, load_thresholds
from .model import SeqModel, SliceModel
from .windowing import preprocess_series, to_hu


def load_dicom_series(paths: list[str]) -> tuple[list[np.ndarray], list[str]]:
    """Read DICOM files of one axial series -> (HU slices ordered inferior->superior, file names)."""
    import pydicom
    items = []
    for p in paths:
        ds = pydicom.dcmread(p, force=True)
        if "PixelData" not in ds:
            continue
        raw = ds.pixel_array
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        inter = float(getattr(ds, "RescaleIntercept", 0.0))
        pos = getattr(ds, "ImagePositionPatient", None)
        z = float(pos[2]) if pos is not None else float(getattr(ds, "InstanceNumber", 0))
        items.append((z, to_hu(raw, slope, inter), str(p)))
    if not items:
        raise ValueError("no images with pixel data found")
    items.sort(key=lambda t: t[0])
    return [h for _, h, _ in items], [n for _, _, n in items]


def stack_context(imgs: list[np.ndarray], context: int) -> torch.Tensor:
    """(H, W, 3) uint8 list -> (S, 3 * (2k + 1), H, W) uint8 tensor with clamped neighbours."""
    n = len(imgs)
    out = []
    for r in range(n):
        idx = [min(max(r + d, 0), n - 1) for d in range(-context, context + 1)]
        out.append(np.concatenate([imgs[j] for j in idx], axis=2).transpose(2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(np.stack(out)))


def _existing(path: str) -> str | None:
    return path if os.path.exists(path) else None


class Predictor:
    def __init__(self, stage1_ckpt: str, stage2_ckpt: str | None = None, device: str | None = None,
                 thresholds: str | None = None, calibration: str | None = None):
        """thresholds / calibration: paths to the JSON files train_seq writes. By default they are
        looked up next to the stage-2 checkpoint; without them p_final is uncalibrated and
        decisions use 0.5."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(stage1_ckpt, map_location=self.device, weights_only=False)
        a = ck["args"]
        self.context, self.img_size = a["context"], a["img_size"]
        self.s1 = SliceModel(a["backbone"], in_chans=ck["in_chans"], pretrained=False).to(self.device).eval()
        self.s1.load_state_dict(ck["model"])
        self.s2 = None
        if stage2_ckpt:
            c2 = torch.load(stage2_ckpt, map_location=self.device, weights_only=False)
            self.s2 = SeqModel(c2["in_dim"], hidden=c2["hidden"]).to(self.device).eval()
            self.s2.load_state_dict(c2["model"])
        side = os.path.dirname(stage2_ckpt) if stage2_ckpt else None
        thresholds = thresholds or (side and _existing(os.path.join(side, "thresholds.json")))
        calibration = calibration or (side and _existing(os.path.join(side, "calibration.json")))
        self.cal = load_calibration(calibration) if calibration and self.s2 is not None else None
        th = load_thresholds(thresholds) if thresholds else None
        if th is not None and self.s2 is None:
            th = th.get("stage1")                 # stage-1-only predictions need stage-1 thresholds
        half = [0.5] * len(LABELS)
        self.thresholds = th or {"slice": {"f1": half, "sens": half}, "series": {"f1": half, "sens": half}}
        self.has_tuned_thresholds = th is not None

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device).float() / 255.0
        if x.shape[-1] != self.img_size:
            x = torch.nn.functional.interpolate(x, size=(self.img_size,) * 2, mode="bilinear", align_corners=False)
        return (x - 0.45) / 0.25

    def model_inputs(self, imgs: list[np.ndarray]) -> torch.Tensor:
        """Preprocessed images (brain, subdural, bone) -> model input in the training channel order.

        Training reads the stored JPEGs with cv2 (which treats the stored array as BGR) and then
        flips the channels (dataset.py), so the trained model sees (bone, subdural, brain) per slice.
        The checkpoint is trained on that order, so inference must match it.
        """
        return stack_context([np.ascontiguousarray(im[..., ::-1]) for im in imgs], self.context)

    @torch.no_grad()
    def predict_series(self, hus: list[np.ndarray], batch: int = 32) -> dict:
        imgs = preprocess_series(hus)
        x = self.model_inputs(imgs)
        logits, feats = [], []
        for i in range(0, len(x), batch):
            l, f = self.s1(self._prep(x[i:i + batch]), return_features=True)
            logits.append(l); feats.append(f)
        logits, feats = torch.cat(logits), torch.cat(feats)
        res = {"images": imgs, "inputs": x, "p_stage1": torch.sigmoid(logits).cpu().numpy()}
        if self.s2 is not None:
            m = torch.ones(1, len(x), dtype=torch.bool, device=self.device)
            z = self.s2(feats[None], logits[None], m)[0]
            res["p_raw"] = torch.sigmoid(z).cpu().numpy()
            res["p_final"] = calibrate(res["p_raw"], self.cal).astype(np.float32)
        else:
            res["p_raw"] = res["p_final"] = res["p_stage1"]
        res["labels"] = LABELS
        return res

    def decisions(self, p: np.ndarray, mode: str = "f1") -> dict:
        """Multi-label calls for one series: per slice (S, 6) bool and for the scan (6,) bool."""
        series = decide(p.max(0, keepdims=True), self.thresholds["series"][mode])[0]
        return {"slice": decide(p, self.thresholds["slice"][mode]), "series": series,
                "detected": [l for l, on in zip(LABELS, series) if on]}

    def gradcam(self, inp: torch.Tensor, class_idx: int, layer: str = "last",
                method: str = "gradcam", model: SliceModel | None = None) -> np.ndarray:
        """Class activation map for one slice. inp: (C, H, W) uint8 model input
        (predict_series()['inputs'] or SliceDataset). Returns (H, W) in [0, 1].

        layer:  "last" = final feature map (stride 32, 12x12 at 384 px)
                "mid"  = last stride-16 stage (24x24 at 384 px): sharper, slightly less class-specific
        method: "gradcam"  = channel weights = spatially averaged gradients (Selvaraju et al. 2017)
                "hirescam" = gradient x activation per position, then summed (Draelos & Carin 2020);
                             faithful to what the score actually used at each location
        model:  optional other SliceModel with the same architecture (randomisation sanity check)
        """
        m = model or self.s1
        x = self._prep(inp[None])
        bb = m.backbone
        acts = {}
        handle = None
        if layer == "mid":
            name = [f["module"] for f in bb.feature_info if f["reduction"] == 16][-1]

            def keep(mod, i, o):          # must return None, or it would replace the output
                o.retain_grad()
                acts["a"] = o

            handle = bb.get_submodule(name).register_forward_hook(keep)
        elif layer != "last":
            raise ValueError(layer)
        try:
            with torch.enable_grad():
                fmap = bb.forward_features(x)
                fmap.retain_grad()
                pooled = bb.forward_head(fmap, pre_logits=True)
                score = m.head(pooled)[0, class_idx]
                m.zero_grad(set_to_none=True)
                score.backward()
        finally:
            if handle is not None:
                handle.remove()
        a = acts.get("a", fmap)
        g = a.grad
        if method == "gradcam":
            cam = (g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True)
        elif method == "hirescam":
            cam = (g * a).sum(1, keepdim=True)
        else:
            raise ValueError(method)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(cam, size=inp.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        return cam / cam.max() if cam.max() > 0 else cam
