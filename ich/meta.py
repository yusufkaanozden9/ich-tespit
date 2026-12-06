"""Slice-level metadata: labels, slice order within series, patient-level split."""
from __future__ import annotations

import hashlib

import pandas as pd

from .config import LABELS, SPLITS


def patient_bucket(patient_id: str) -> int:
    return int(hashlib.md5(patient_id.encode()).hexdigest(), 16) % 100


def split_of(patient_id: str) -> str:
    b = patient_bucket(patient_id)
    for name, rng in SPLITS.items():
        if b in rng:
            return name
    raise AssertionError(b)


def build_metadata(slice_labels_csv: str) -> pd.DataFrame:
    """Read the source `slice_labels.csv` and return one row per slice with:

    patient_id, series_id, filename, stem, rank (0-based position in series,
    ordered by instance number), n_slices, split, and the 6 label columns.
    """
    df = pd.read_csv(slice_labels_csv)
    df = df.rename(columns={"patient_ID": "patient_id", "study_ID": "study_id", "series_ID": "series_id"})
    df["stem"] = df["filename"].str.replace(".png", "", regex=False)
    df["instance"] = df["filename"].str.slice(2, 8).astype(int)
    df = df.sort_values(["series_id", "instance"]).reset_index(drop=True)
    df["rank"] = df.groupby("series_id").cumcount()
    df["n_slices"] = df.groupby("series_id")["rank"].transform("size")
    df["split"] = df["patient_id"].map(split_of)
    cols = ["patient_id", "study_id", "series_id", "filename", "stem", "rank", "n_slices", "split"] + LABELS
    df = df[cols].copy()
    df[LABELS] = df[LABELS].astype("int8")
    return df
