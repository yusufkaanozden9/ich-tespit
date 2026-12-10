"""External validation on CQ500 (Chilamkurthy et al., Lancet 2018).

491 non-contrast head CTs from hospitals in New Delhi, India. Three radiologists read every scan
(scan-level labels, no slices). Different country, scanners and protocols from RSNA, and the model
never saw any of it. License: CC BY-NC-SA 4.0 (non-commercial).

The ground truth here is the majority of the 3 reads. Each scan has several series (thin/thick,
soft/bone kernel); we use one: soft-tissue kernel, slice thickness closest to 5 mm (like RSNA).
Thresholds are the RSNA ones (thresholds.json, scan level), not re-tuned here.

    python -m ich.cq500 run    --stage1 .../best.pt --stage2-dir .../stage2_v2 --out .../cq500_v2
    python -m ich.cq500 report --out .../cq500_v2 [--stage2-dir ...]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import zipfile

import numpy as np
import pandas as pd

from .config import LABELS

BASE = "https://s3.ap-south-1.amazonaws.com/qure.headct.study"
N_SCANS = 491
READ_COLS = {"any": "ICH", "epidural": "EDH", "intraparenchymal": "IPH", "intraventricular": "IVH",
             "subarachnoid": "SAH", "subdural": "SDH", "fracture": "Fracture",
             "calvarial_fracture": "CalvarialFracture"}


# ---------------------------------------------------------------- labels

def majority_labels(reads: pd.DataFrame) -> pd.DataFrame:
    """reads.csv -> one row per scan (index = name like 'CQ500-CT-427'), 1 if >= 2 of 3 readers said yes."""
    out = pd.DataFrame({k: (sum(reads[f"R{r}:{c}"] for r in (1, 2, 3)) >= 2).astype(int).values
                        for k, c in READ_COLS.items()})
    name_col = next(c for c in reads.columns if c.strip().lower() == "name")   # the real file says "name"
    out.index = reads[name_col].astype(str).str.strip().values
    return out


# fixed column order of predictions.csv (rows are appended one at a time)
PRED_COLS = (["name", "series", "n_slices", "thickness", "n_series"] + [f"p_{l}" for l in LABELS]
             + [f"p1_{l}" for l in LABELS] + ["error"])


def zip_name(scan: str) -> str:
    return f"{scan}.zip"


# ---------------------------------------------------------------- series choice

def pick_series(cands: list[dict]) -> dict | None:
    """cands: {"key", "n", "thickness", "desc"} per series. Soft-tissue kernel, >= 16 slices,
    thickness closest to 5 mm, then most slices."""
    ok = [c for c in cands if c["n"] >= 16 and "bone" not in c["desc"].lower()]
    if not ok:
        return None
    return min(ok, key=lambda c: (abs(c["thickness"] - 5.0) if c["thickness"] else 99.0, -c["n"]))


def series_in_dir(root: str) -> list[dict]:
    """Group the DICOM files under root by folder; read one header per folder."""
    import pydicom
    groups: dict[str, list[str]] = {}
    for d, _, files in os.walk(root):
        dcm = sorted(os.path.join(d, f) for f in files if f.lower().endswith(".dcm"))
        if dcm:
            groups[d] = dcm
    out = []
    for d, files in groups.items():
        h = pydicom.dcmread(files[0], stop_before_pixels=True, force=True)
        th = getattr(h, "SliceThickness", None)
        try:
            th = float(th) if th not in (None, "") else None
        except (TypeError, ValueError):
            th = None
        desc = " ".join(str(x) for x in (os.path.basename(d), getattr(h, "SeriesDescription", ""),
                                          getattr(h, "ConvolutionKernel", "")))
        out.append({"key": d, "n": len(files), "thickness": th, "desc": desc, "files": files})
    return out


# ---------------------------------------------------------------- download + predict

def download(name: str, dest: str, base: str = BASE, retries: int = 3) -> str:
    import requests
    path = os.path.join(dest, name)
    for k in range(retries):
        try:
            with requests.get(f"{base}/{name}", stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(path + ".part", "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            os.replace(path + ".part", path)
            return path
        except Exception:
            if k == retries - 1:
                raise
    return path


def predict_zip(pred_obj, zip_path: str, work: str) -> dict:
    from .inference import load_dicom_series
    ex = zip_path[:-4]
    shutil.rmtree(ex, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(ex)
    try:
        cands = series_in_dir(ex)
        s = pick_series(cands)
        if s is None:
            raise ValueError(f"no usable series among {[(c['desc'], c['n']) for c in cands]}")
        hus, _ = load_dicom_series(s["files"])
        r = pred_obj.predict_series(hus)
        row = {"series": os.path.relpath(s["key"], ex), "n_slices": len(hus), "thickness": s["thickness"],
               "n_series": len(cands)}
        row.update({f"p_{l}": float(v) for l, v in zip(LABELS, r["p_final"].max(0))})
        row.update({f"p1_{l}": float(v) for l, v in zip(LABELS, r["p_stage1"].max(0))})
        return row
    finally:
        shutil.rmtree(ex, ignore_errors=True)


def scan_names(limit: int = 0) -> list[str]:
    names = [f"CQ500-CT-{i}" for i in range(N_SCANS)]
    return names[:limit] if limit else names


def run(pred_obj, out: str, work: str, limit: int = 0, base: str = BASE, prefetch: int = 3) -> pd.DataFrame:
    """Resumable: one row per scan appended to <out>/predictions.csv; finished scans are skipped."""
    os.makedirs(out, exist_ok=True); os.makedirs(work, exist_ok=True)
    csv = os.path.join(out, "predictions.csv")
    done = set()
    if os.path.exists(csv):                      # failed scans (no prediction) are retried
        prev = pd.read_csv(csv).drop_duplicates("name", keep="last")
        done = set(prev.loc[prev["p_any"].notna(), "name"])
    todo = [n for n in scan_names(limit) if n not in done]
    print(f"CQ500: {len(done)} done, {len(todo)} to go", flush=True)
    with cf.ThreadPoolExecutor(prefetch) as pool:
        futs = {n: pool.submit(download, zip_name(n), work, base) for n in todo[:prefetch]}
        for i, name in enumerate(todo):
            if i + prefetch < len(todo):
                nxt = todo[i + prefetch]
                futs[nxt] = pool.submit(download, zip_name(nxt), work, base)
            row = {"name": name}
            zp = None
            try:
                zp = futs.pop(name).result()
                row.update(predict_zip(pred_obj, zp, work))
            except Exception as e:                       # keep going; the report lists failures
                row["error"] = f"{type(e).__name__}: {e}"[:300]
            finally:
                if zp and os.path.exists(zp):
                    os.remove(zp)
            pd.DataFrame([row]).reindex(columns=PRED_COLS).to_csv(csv, mode="a", header=not os.path.exists(csv),
                                                                  index=False)
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                print(f"  {i + 1}/{len(todo)}  last: {name} {row.get('series', row.get('error'))}", flush=True)
    return pd.read_csv(csv)


# ---------------------------------------------------------------- report

def report(pred: pd.DataFrame, labels: pd.DataFrame, th: dict | None = None, n_boot: int = 1000) -> dict:
    """Scan-level AUC / AP (+ bootstrap CI), and sensitivity/specificity at the RSNA thresholds."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from .metrics import bootstrap_ci, multilabel_report
    pred = pred.drop_duplicates("name", keep="last")       # a retried scan keeps its latest row
    ok = pred[pred["p_any"].notna()] if "p_any" in pred else pred.iloc[:0]
    ok = ok[ok["name"].isin(labels.index)]
    y = labels.loc[ok["name"], LABELS].values
    rep: dict = {"n_scans": int(len(ok)), "n_failed": int(len(pred) - len(ok)),
                 "failed": pred.loc[~pred["name"].isin(ok["name"]), ["name"] + (["error"] if "error" in pred else [])]
                 .astype(str).values.tolist(),
                 "n_positive": {l: int(y[:, j].sum()) for j, l in enumerate(LABELS)}}
    for stage, pre in (("stage2", "p_"), ("stage1", "p1_")):
        p = ok[[f"{pre}{l}" for l in LABELS]].values
        r = {"auc": {}, "ap": {}}
        for j, l in enumerate(LABELS):
            if 0 < y[:, j].sum() < len(y):
                r["auc"][l] = float(roc_auc_score(y[:, j], p[:, j]))
                r["ap"][l] = float(average_precision_score(y[:, j], p[:, j]))
        if n_boot:
            r["ci95"] = bootstrap_ci(y, p, np.arange(len(y)), n_boot=n_boot)
        if th is not None:
            t = th if stage == "stage2" else th.get("stage1", th)
            r["at_rsna_thresholds"] = {m: multilabel_report(y, p, t["series"][m])["per_class"] for m in ("f1", "sens")}
        rep[stage] = r
    rep["fracture_response"] = fracture_response(ok, labels)
    return rep


def fracture_response(ok: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Shortcut check: does a type's score rise with a calvarial fracture in scans that do NOT have
    that bleed? AUC(score -> fracture) in two groups:
      neg_for_type: scans without this bleed type (other bleeds allowed: fractures come with bleeds, so
                    some rise is expected for every type),
      no_bleed:     scans without any intracranial bleed (the cleanest test).
    A type that rises far more than the others is using trauma signs rather than the bleed itself."""
    from sklearn.metrics import roc_auc_score
    lab = labels.loc[ok["name"]]
    frac = lab["calvarial_fracture"].values
    out = {}
    for l in LABELS:
        p = ok[f"p_{l}"].values
        r = {}
        for grp, m in (("neg_for_type", lab[l].values == 0), ("no_bleed", lab["any"].values == 0)):
            f = frac[m]
            if 0 < f.sum() < len(f):
                r[grp] = {"auc": float(roc_auc_score(f, p[m])), "n_fracture": int(f.sum()), "n": int(len(f)),
                          "median_p_fracture": float(np.median(p[m][f == 1])),
                          "median_p_no_fracture": float(np.median(p[m][f == 0]))}
        out[l] = r
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage1")
    ap.add_argument("--stage2-dir")
    ap.add_argument("--work", default="/content/cq500_tmp")
    ap.add_argument("--limit", type=int, default=0, help="first N scans only (quick check)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        from .inference import Predictor
        s2 = os.path.join(a.stage2_dir, "seq_best.pt") if a.stage2_dir else None
        pred_obj = Predictor(a.stage1, s2 if s2 and os.path.exists(s2) else None, device=a.device)
        print("tuned thresholds:", pred_obj.has_tuned_thresholds, flush=True)
        run(pred_obj, a.out, a.work, a.limit, a.base)
        return
    reads_path = os.path.join(a.out, "reads.csv")
    if not os.path.exists(reads_path):
        download("reads.csv", a.out, a.base)
    labels = majority_labels(pd.read_csv(reads_path))
    th = None
    if a.stage2_dir and os.path.exists(os.path.join(a.stage2_dir, "thresholds.json")):
        from .decision import load_thresholds
        th = load_thresholds(os.path.join(a.stage2_dir, "thresholds.json"))
    rep = report(pd.read_csv(os.path.join(a.out, "predictions.csv")), labels, th, a.n_boot)
    with open(os.path.join(a.out, "cq500_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps({k: v for k, v in rep.items() if k != "failed"}, indent=2))


if __name__ == "__main__":
    main()
