"""Datasets for stage 1 (slice CNN) and stage 2 (series sequence model).

Images on disk: <image_root>/<series_id>/<stem>.jpg, (384, 384, 3) uint8,
channels as stored = brain / subdural / bone windows (model input order is reversed,
see SliceDataset._load).

Stage-1 input for slice r is the 3 windows of slices r-k..r+k stacked
(clamped at the series ends) -> (3 * (2k + 1), H, W) uint8 tensor.
Augmentation runs on the GPU (see augment.py) because Colab has 2 CPU cores.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import LABELS, WINDOWS
from .windowing import apply_window

# bone-window pixel value of 300 HU (stored images: channel 2 = bone window; model order: channel 0)
_BONE_U8 = int(apply_window(np.array([300.0]), *WINDOWS[2])[0])


def inside_skull(bone_u8: np.ndarray) -> np.ndarray | None:
    """Bone-window slice (uint8) -> mask of the skull and everything it encloses.
    None when the skull ring is open in this slice (skull base, vertex)."""
    from scipy import ndimage
    bone = ndimage.binary_closing(bone_u8 > _BONE_U8, iterations=2)
    filled = ndimage.binary_fill_holes(bone)
    if (filled & ~bone).mean() < 0.05:
        return None
    return filled


def filter_available(df: pd.DataFrame, image_root: str) -> pd.DataFrame:
    """Drop slices whose JPEG is missing (failed decode at preprocessing time)
    and recompute rank / n_slices so neighbours stay consistent."""
    exists = [os.path.exists(os.path.join(image_root, s, f"{t}.jpg"))
              for s, t in zip(df["series_id"].values, df["stem"].values)]
    df = df[np.array(exists)].copy()
    df = df.sort_values(["series_id", "rank"]).reset_index(drop=True)
    df["rank"] = df.groupby("series_id").cumcount()
    df["n_slices"] = df.groupby("series_id")["rank"].transform("size")
    return df


class SliceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: str, context: int = 1, mask_outside: float = 0.0):
        """mask_outside: probability of blanking everything outside the skull (training-time
        augmentation against shortcuts such as scalp swelling; see xai.py)."""
        self.df = df.reset_index(drop=True)
        self.mask_outside = mask_outside
        self.root = image_root
        self.context = context
        # stems of each series in order, to find neighbours by rank
        self.series_stems = {sid: g["stem"].tolist()
                             for sid, g in self.df.sort_values("rank").groupby("series_id", sort=False)}
        self.sids = self.df["series_id"].values
        self.ranks = self.df["rank"].values
        self.y = self.df[LABELS].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def _load(self, sid: str, stem: str) -> np.ndarray:
        img = cv2.imread(os.path.join(self.root, sid, f"{stem}.jpg"), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"{sid}/{stem}")
        # preprocess.py encoded (brain, subdural, bone) as if BGR, so imread returns that order and
        # this flip makes it (bone, subdural, brain). Trained models use this order: keep it, and use
        # Predictor.model_inputs() to build inputs from DICOM.
        return img[..., ::-1]

    def __getitem__(self, i):
        sid, r = self.sids[i], int(self.ranks[i])
        stems = self.series_stems[sid]
        idx = [min(max(r + d, 0), len(stems) - 1) for d in range(-self.context, self.context + 1)]
        x = np.concatenate([self._load(sid, stems[j]) for j in idx], axis=2)  # H, W, C
        if self.mask_outside and np.random.random() < self.mask_outside:
            m = inside_skull(x[..., 3 * self.context])          # bone window of the centre slice
            if m is not None:
                x = x * m[..., None].astype(np.uint8)           # outside -> 0 (air) in every window
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        return x, torch.from_numpy(self.y[i])


def parse_oversample(spec: str | None) -> dict[str, int]:
    """"epidural:3,subarachnoid:2" -> {"epidural": 3, "subarachnoid": 2}."""
    out: dict[str, int] = {}
    for part in (spec or "").split(","):
        if not part.strip():
            continue
        name, k = part.split(":")
        name = name.strip()
        if name not in LABELS or name == "any":
            raise ValueError(f"unknown subtype {name!r}; choose from {LABELS[1:]}")
        out[name] = int(k)
        if out[name] < 1:
            raise ValueError("oversample factor must be >= 1")
    return out


def epoch_indices(df: pd.DataFrame, neg_ratio: float, seed: int, epoch: int,
                  oversample: dict[str, int] | None = None) -> np.ndarray:
    """All positive slices + `neg_ratio` x as many random negatives, shuffled.

    oversample {"epidural": 3}: slices positive for that subtype appear 3 times per epoch
    (a slice with several oversampled subtypes gets the largest factor). Negatives are still
    counted from the number of distinct positive slices.
    Deterministic in (seed, epoch) so an interrupted epoch can be resumed. With no
    oversample the result is identical to the original sampler.
    neg_ratio <= 0 means use every slice.
    """
    rng = np.random.default_rng([seed, epoch])
    anyc = df["any"].values
    pos = np.nonzero(anyc == 1)[0]
    neg = np.nonzero(anyc == 0)[0]
    if neg_ratio > 0:
        n = min(len(neg), int(round(neg_ratio * len(pos))))
        neg = rng.choice(neg, n, replace=False)
    extra = []
    if oversample:
        k = np.ones(len(df), dtype=int)
        for name, f in oversample.items():
            k = np.where(df[name].values == 1, np.maximum(k, f), k)
        extra = [np.repeat(pos, k[pos] - 1)]
    idx = np.concatenate([pos, neg, *extra])
    rng.shuffle(idx)
    return idx


class SeriesFeatureDataset(Dataset):
    """Stage 2: one item per series = (features (S, D), stage-1 logits (S, 6), labels (S, 6))."""

    def __init__(self, feats: dict[str, np.ndarray], logits: dict[str, np.ndarray],
                 labels: dict[str, np.ndarray], series_ids: list[str]):
        self.f, self.l, self.y, self.ids = feats, logits, labels, list(series_ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        s = self.ids[i]
        return (torch.from_numpy(self.f[s].astype(np.float32)),
                torch.from_numpy(self.l[s].astype(np.float32)),
                torch.from_numpy(self.y[s].astype(np.float32)), s)


def pad_collate(batch):
    """Pad variable-length series; mask is True on real slices."""
    feats, logits, ys, ids = zip(*batch)
    n = max(f.shape[0] for f in feats)
    B, D = len(feats), feats[0].shape[1]
    F = torch.zeros(B, n, D); L = torch.zeros(B, n, logits[0].shape[1])
    Y = torch.zeros(B, n, ys[0].shape[1]); M = torch.zeros(B, n, dtype=torch.bool)
    for b, (f, l, y) in enumerate(zip(feats, logits, ys)):
        k = f.shape[0]
        F[b, :k], L[b, :k], Y[b, :k], M[b, :k] = f, l, y, True
    return F, L, Y, M, list(ids)
