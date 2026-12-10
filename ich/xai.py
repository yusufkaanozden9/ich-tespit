"""Are the Grad-CAM heatmaps faithful? Quantitative checks + an honest example grid.

    python -m ich.xai --data-root /content/data/images --meta /content/data/metadata.csv \
        --stage1 .../stage1/best.pt --stage2-dir .../stage2 --out .../stage2/xai [--n 500]

Checks, on randomly sampled test slices with a bleed (never on the most confident only):
1. Where does the heat go? Share of CAM mass inside the skull (intracranial soft tissue),
   on bone, and outside the skull (scalp, air, table). A model leaning on skull edges or
   artefacts would put much of its mass outside the intracranial region.
2. Model randomisation (Adebayo et al. 2018): re-initialise the last stages, recompute the CAM
   and correlate with the original. A faithful map must change, so the correlation should be low.
   High correlation means the map mostly reflects the image (edges), not the trained model.
3. Class sensitivity: on slices with several bleed types, how different are the per-type maps?

Writes xai_report.json and example_grid.png (true types vs thresholded predictions, one CAM per
detected or missed type, correct and failed cases).
"""
from __future__ import annotations

import argparse
import copy
import json
import os

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import spearmanr

from .config import LABELS, WINDOWS

SHORT = dict(zip(LABELS, ["ANY", "EDH", "IPH", "IVH", "SAH", "SDH"]))


# ---------------------------------------------------------------- anatomy masks from window images

def window_to_hu(v: np.ndarray, center: float, width: float) -> np.ndarray:
    """Inverse of windowing.apply_window (exact inside the window, clipped outside)."""
    return center - width / 2 + np.asarray(v, np.float32) / 255.0 * width


def region_masks(img: np.ndarray) -> dict[str, np.ndarray]:
    """img: (H, W, 3) uint8 in preprocess order (brain, subdural, bone windows).

    -> boolean masks 'intracranial' (soft tissue enclosed by the skull), 'bone', 'outside'.
    'intracranial' is empty when the skull ring is open in this slice (skull base, vertex);
    such slices are skipped by the energy check."""
    hu_bone = window_to_hu(img[..., 2], *WINDOWS[2])       # wide window: bone vs not bone
    hu_soft = window_to_hu(img[..., 1], *WINDOWS[1])       # subdural window: -20..180 HU
    bone = hu_bone > 300
    bone = ndimage.binary_closing(bone, iterations=2)
    filled = ndimage.binary_fill_holes(bone)
    inside = filled & ~bone & (hu_soft > -15) & (hu_soft < 175)
    inside = ndimage.binary_opening(inside, iterations=1)
    return {"intracranial": inside, "bone": bone, "outside": ~filled}


def energy_fractions(cam: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float] | None:
    total = float(cam.sum())
    if total <= 0 or masks["intracranial"].mean() < 0.05:
        return None
    return {k: float(cam[m].sum() / total) for k, m in masks.items()}


def cam_similarity(a: np.ndarray, b: np.ndarray, size: int = 48) -> float:
    """Spearman rank correlation of two maps (downsampled: CAMs are smooth)."""
    import cv2
    ra = cv2.resize(a.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA).ravel()
    rb = cv2.resize(b.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA).ravel()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(spearmanr(ra, rb)[0])


def randomized_copy(model, n_stages: int = 2, seed: int = 0):
    """Copy of a SliceModel with the head and the last `n_stages` backbone stages re-initialised."""
    import torch
    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    bb = m.backbone
    stages = [f["module"] for f in bb.feature_info][-n_stages:]
    mods = [bb.get_submodule(s) for s in stages] + [m.head]
    for name in ("conv_head", "bn2"):              # EfficientNet head conv after the last stage
        if hasattr(bb, name):
            mods.append(getattr(bb, name))
    for mod in mods:
        for sub in mod.modules():
            if hasattr(sub, "reset_parameters"):
                sub.reset_parameters()
    return m.eval()


# ---------------------------------------------------------------- sampling + loading

def to_display(x_model: np.ndarray) -> np.ndarray:
    """Model input slice (C, H, W) in training order -> centre slice (H, W, 3) in preprocess
    order (brain, subdural, bone), for masks and display."""
    c = x_model.shape[0] // 2 - 1                  # centre slice's 3 channels start here
    return np.ascontiguousarray(np.transpose(x_model[c:c + 3][::-1], (1, 2, 0)))


def pick_examples(pred: pd.DataFrame, th: list[float], n_each: int = 2, seed: int = 0) -> list[dict]:
    """Honest examples from test_predictions (p2_*): multi-type hits, missed bleeds,
    epidural called subdural, false alarms. Random within each category."""
    from .decision import decide
    rng = np.random.default_rng(seed)
    y = pred[LABELS].values.astype(bool)
    d = decide(pred[[f"p2_{l}" for l in LABELS]].values, th)
    cats = {
        "multi-type, all found": (y[:, 1:].sum(1) >= 2) & (d[:, 1:] >= y[:, 1:]).all(1),
        "multi-type, some missed": (y[:, 1:].sum(1) >= 2) & ~(d[:, 1:] >= y[:, 1:]).all(1),
        "bleed missed": y[:, 0] & ~d[:, 0],
        "epidural called subdural": y[:, 1] & ~d[:, 1] & d[:, 5],
        "false alarm": ~y[:, 0] & d[:, 0],
    }
    out = []
    for cat, m in cats.items():
        idx = np.flatnonzero(m)
        for i in rng.choice(idx, min(n_each, len(idx)), replace=False):
            out.append({"category": cat, "row": int(i)})
    return out


def load_inputs(meta: pd.DataFrame, data_root: str, keys: list[tuple[str, str]], context: int):
    """(series_id, stem) pairs -> model inputs (C, H, W) uint8 tensors, loaded exactly like training."""
    from .dataset import SliceDataset, filter_available
    sids = {s for s, _ in keys}
    df = filter_available(meta[meta.series_id.isin(sids)].copy(), data_root)
    ds = SliceDataset(df, data_root, context)
    pos = {(s, t): i for i, (s, t) in enumerate(zip(ds.df.series_id, ds.df.stem))}
    return [ds[pos[k]][0] if k in pos else None for k in keys]


# ---------------------------------------------------------------- main checks

def sample_rows(preds: pd.DataFrame, n_per_type: int, seed: int = 0) -> np.ndarray:
    """Up to n_per_type bleeding slices per subtype (union, sorted). Stratified so rare types
    (epidural: ~1% of bleeding slices) get enough slices for a stable estimate."""
    rng = np.random.default_rng(seed)
    rows = set()
    for l in LABELS[1:]:
        idx = np.flatnonzero(preds[l].values == 1)
        rows.update(rng.choice(idx, min(n_per_type, len(idx)), replace=False).tolist())
    return np.array(sorted(rows), dtype=int)


def run(pred_obj, meta, data_root, preds: pd.DataFrame, th: list[float], n_per_type: int = 80,
        n_random: int = 60, seed: int = 0, layer: str = "last") -> tuple[dict, list]:
    rows = sample_rows(preds, n_per_type, seed)
    keys = [(preds.series_id.iat[i], str(preds.stem.iat[i])) for i in rows]
    xs = load_inputs(meta, data_root, keys, pred_obj.context)
    rand_model = randomized_copy(pred_obj.s1)
    per_class: dict[str, list] = {l: [] for l in LABELS[1:]}
    rand_corr, multi_corr = [], []
    for k, (i, x) in enumerate(zip(rows, xs)):
        if x is None:
            continue
        img = to_display(x.numpy())
        masks = region_masks(img)
        true = [j for j in range(1, len(LABELS)) if preds[LABELS[j]].iat[i] == 1]
        cams = {}
        for j in true:
            cams[j] = pred_obj.gradcam(x, j, layer=layer)
            e = energy_fractions(cams[j], masks)
            if e is not None:
                # area share of each region: what a map spread evenly over the image would get.
                # lift = energy / area; > 1 means the map prefers that region beyond its size.
                for r, m in masks.items():
                    a = float(m.mean())
                    e[f"area_{r}"] = a
                    e[f"lift_{r}"] = e[r] / a if a > 0 else float("nan")
                per_class[LABELS[j]].append(e)
        if k < n_random and true:
            j = true[0]
            rand_corr.append(cam_similarity(cams[j], pred_obj.gradcam(x, j, layer=layer, model=rand_model)))
        if len(true) >= 2:
            multi_corr.append(cam_similarity(cams[true[0]], cams[true[1]]))

    def summ(v):
        v = np.asarray([a for a in v if np.isfinite(a)])
        return {"mean": float(v.mean()), "median": float(np.median(v)), "n": int(len(v))} if len(v) else None

    energy = {}
    for l, es in per_class.items():
        if es:
            energy[l] = {r: summ([e[r] for e in es]) for r in es[0]}
    report = {
        "layer": layer, "n_slices": int(len(rows)),
        "energy_by_true_type": energy,
        "randomization_spearman": summ(rand_corr),
        "between_type_spearman_multi_bleed": summ(multi_corr),
        "how_to_read": {
            "energy": "share of CAM mass per region; a faithful bleed detector puts most of it intracranially "
                      "(subdural/epidural also hug the bone edge)",
            "area/lift": "area_* = region share of the image (chance level for a flat map); "
                         "lift_* = energy / area, > 1 = the map prefers that region",
            "randomization_spearman": "low (<0.3) = the map depends on the trained weights, as it should",
            "between_type_spearman": "lower = per-type maps point at different places",
        },
    }
    return report, rows


def example_grid(pred_obj, meta, data_root, preds: pd.DataFrame, th: list[float], path: str,
                 n_each: int = 2, seed: int = 0, layer: str = "last"):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .decision import decide
    ex = pick_examples(preds, th, n_each, seed)
    if not ex:
        return []
    keys = [(preds.series_id.iat[e["row"]], str(preds.stem.iat[e["row"]])) for e in ex]
    xs = load_inputs(meta, data_root, keys, pred_obj.context)
    probs = preds[[f"p2_{l}" for l in LABELS]].values
    d = decide(probs, th)
    max_cams = 3
    fig, axes = plt.subplots(len(ex), 1 + max_cams, figsize=(3.1 * (1 + max_cams), 3.3 * len(ex)))
    axes = np.atleast_2d(axes)
    for r, (e, x) in enumerate(zip(ex, xs)):
        for a in axes[r]:
            a.axis("off")
        if x is None:
            continue
        i = e["row"]
        img = to_display(x.numpy())
        brain = img[..., 0]
        true = [l for l in LABELS[1:] if preds[l].iat[i] == 1]
        called = [l for j, l in enumerate(LABELS) if j and d[i, j]]
        axes[r, 0].imshow(brain, cmap="gray")
        axes[r, 0].set_title(f"{e['category']}\ntrue: {', '.join(SHORT[l] for l in true) or 'none'}\n"
                             f"called: {', '.join(SHORT[l] for l in called) or 'none'}", fontsize=8)
        show = list(dict.fromkeys(called + true))[:max_cams] or [LABELS[1 + int(probs[i, 1:].argmax())]]
        for c, l in enumerate(show, 1):
            j = LABELS.index(l)
            cam = pred_obj.gradcam(x, j, layer=layer)
            heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
            over = (0.6 * np.repeat(brain[..., None], 3, 2) + 0.4 * heat).astype(np.uint8)
            mark = ("✓" if l in true else "✗ false") if l in called else "missed"
            axes[r, c].imshow(over)
            axes[r, c].set_title(f"CAM {SHORT[l]}  p={probs[i, j]:.2f}  {mark}", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)
    return ex


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2-dir", required=True, help="folder with seq_best.pt, thresholds.json, test_predictions.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-type", type=int, default=80, help="bleeding slices sampled per subtype")
    ap.add_argument("--n-random", type=int, default=60)
    ap.add_argument("--layer", default="last", choices=["last", "mid"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    from .decision import load_thresholds
    from .inference import Predictor
    os.makedirs(a.out, exist_ok=True)
    s2 = os.path.join(a.stage2_dir, "seq_best.pt")
    pred_obj = Predictor(a.stage1, s2 if os.path.exists(s2) else None, device=a.device)
    th_path = os.path.join(a.stage2_dir, "thresholds.json")
    th = load_thresholds(th_path)["slice"]["f1"] if os.path.exists(th_path) else [0.5] * len(LABELS)
    preds = pd.read_csv(os.path.join(a.stage2_dir, "test_predictions.csv"), dtype={"stem": str})
    meta = pd.read_csv(a.meta, dtype={"stem": str})
    report, _ = run(pred_obj, meta, a.data_root, preds, th, a.n_per_type, a.n_random, a.seed, a.layer)
    with open(os.path.join(a.out, "xai_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    ex = example_grid(pred_obj, meta, a.data_root, preds, th, os.path.join(a.out, "example_grid.png"),
                      seed=a.seed, layer=a.layer)
    print(json.dumps(report, indent=2))
    print(f"example grid: {len(ex)} slices -> {os.path.join(a.out, 'example_grid.png')}")


if __name__ == "__main__":
    main()
