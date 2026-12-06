import io
import os
import tarfile

import cv2
import numpy as np
import pandas as pd
import pytest

from ich.config import LABELS


def fake_ct(rng, n=6, size=128, radius=40):
    """Series of uint16 slices: air (-1000), a skull ring, brain (~35 HU), plus a
    thin 'holder' arc, stored with intercept -1024 like real data."""
    yy, xx = np.mgrid[:size, :size]
    r = np.hypot(yy - size / 2, xx - size / 2)
    out = []
    for k in range(n):
        hu = np.full((size, size), -1000.0)
        rad = radius * (1 - 0.6 * abs(k - n / 2) / n)
        hu[r < rad] = 1000          # skull
        hu[r < rad - 4] = 35 + k    # brain, slice-dependent so order is checkable
        hu[(r > size / 2 - 3) & (r < size / 2 - 2) & (yy > size / 2)] = 200  # holder arc
        hu += rng.normal(0, 2, hu.shape)
        out.append(np.clip(hu + 1024, 0, 65535).astype(np.uint16))
    return out


@pytest.fixture
def source_tar(tmp_path):
    """images.tar-like archive: 3 series, slices stored out of order, + rescale csv + labels csv."""
    rng = np.random.default_rng(0)
    path = tmp_path / "images.tar"
    rescale, labels = [], []
    with tarfile.open(path, "w") as tf:
        for si in range(3):
            pid, stid, sid = f"ID_p{si % 2}", f"ID_st{si}", f"ID_se{si}"
            slices = fake_ct(rng, n=5 + si)
            order = rng.permutation(len(slices))
            for k in order:
                ok, png = cv2.imencode(".png", slices[k])
                name = f"IM{k + 1:06d}_ID_x{si}{k}"
                ti = tarfile.TarInfo(f"images/{pid}/{stid}/{sid}/{name}.png")
                ti.size = len(png)
                tf.addfile(ti, io.BytesIO(png.tobytes()))
            rescale.append([pid, stid, sid, "Axial", 1.0, -1024.0])
            for k in range(len(slices)):
                lab = [int(k == 2)] + [int(k == 2 and j == 3) for j in range(5)]
                labels.append([pid, stid, sid, f"IM{k + 1:06d}_ID_x{si}{k}.png", *lab, 0, lab[0]])
    rc = tmp_path / "rescale_values.csv"
    pd.DataFrame(rescale, columns=["patient_id", "study_id", "series_id", "plane",
                                   "rescale_slope", "rescale_intercept"]).to_csv(rc, index=False)
    lc = tmp_path / "slice_labels.csv"
    pd.DataFrame(labels, columns=["patient_ID", "study_ID", "series_ID", "filename", *LABELS,
                                  "epidural_subdural", "any_hemorrhage"]).to_csv(lc, index=False)
    return path, rc, lc


@pytest.fixture
def image_dir(tmp_path):
    """Preprocessed-looking jpg folder + metadata dataframe (4 series x 5 slices).
    Each slice's pixels encode (series, rank) so neighbour stacking can be checked."""
    root = tmp_path / "images"
    rows = []
    for si in range(4):
        sid = f"S{si}"
        os.makedirs(root / sid)
        for r in range(5):
            img = np.full((32, 32, 3), 10 * r + 50 * si, np.uint8)
            cv2.imwrite(str(root / sid / f"IM{r + 1:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 100])
            lab = [int(r == 2 and si % 2 == 0)] + [0, int(r == 2 and si % 2 == 0), 0, 0, 0]
            rows.append([f"P{si}", sid, f"IM{r + 1:06d}", r, 5, ["train", "train", "val", "test"][si], *lab])
    df = pd.DataFrame(rows, columns=["patient_id", "series_id", "stem", "rank", "n_slices", "split", *LABELS])
    return str(root), df
