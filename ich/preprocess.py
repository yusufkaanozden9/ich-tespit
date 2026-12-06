"""Stream the 144 GB source tar, preprocess every series, write ~512 MB tar shards.

Designed for Colab, where the disk cannot hold the source and sessions die:
  * The source is read as an HTTP stream; nothing big is stored.
  * Each finished shard is uploaded to a (private) Hugging Face dataset repo
    and deleted locally.
  * Progress (byte offset in the source of the next unwritten series) is kept
    in a small JSON state file. Put it on Google Drive: after a disconnect,
    rerunning the same command resumes from that offset with an HTTP Range
    request.

Usage:
    python -m ich.preprocess --state /content/drive/MyDrive/ich/state.json \
        --hf-repo <user>/ich-rsna-384 --workers 4
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import pandas as pd
import requests
import urllib3

from .config import HF_SOURCE_REPO, HF_SOURCE_TAR_URL, IMG_SIZE, JPEG_QUALITY
from .windowing import preprocess_series, to_hu

SOURCE_TOTAL_BYTES = 144_339_324_775
# Anything a dropped/garbled HTTP stream can raise. urllib3's ProtocolError
# ("Connection broken: IncompleteRead") is not an OSError, so list it explicitly.
STREAM_ERRORS = (requests.RequestException, urllib3.exceptions.HTTPError, tarfile.ReadError,
                 ConnectionError, OSError, EOFError)
TOTAL_SERIES = 21_744


# ----------------------------------------------------------------- state
@dataclass
class State:
    next_offset: int = 0
    next_shard: int = 0
    n_series: int = 0
    n_slices: int = 0
    done: bool = False
    img_size: int = 0


def load_state(path: str) -> State:
    if os.path.exists(path):
        with open(path) as f:
            return State(**json.load(f))
    return State()


def save_state(path: str, st: State) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(asdict(st), f)
    os.replace(tmp, path)


# ----------------------------------------------------------------- source
def open_stream(source: str, offset: int):
    if source.startswith("http"):
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        tok = os.environ.get("HF_TOKEN")
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        r = requests.get(source, headers=headers, stream=True, timeout=120)
        r.raise_for_status()
        if offset and r.status_code != 206:
            raise RuntimeError("server ignored Range request; cannot resume")
        r.raw.decode_content = True
        return r.raw
    f = open(source, "rb")
    f.seek(offset)
    return f


def iter_series(fileobj, base_offset: int):
    """Yield (series_id, start_offset, [(stem, png_bytes), ...]) per series.

    Relies on the source tar storing each series contiguously.
    `start_offset` is the absolute byte offset of the series' first header, a
    valid point to resume streaming from. Truncated streams raise.
    """
    with tarfile.open(fileobj=fileobj, mode="r|") as tf:
        cur, start, buf = None, None, []
        for m in tf:
            if not m.isfile() or not m.name.endswith(".png"):
                continue
            parts = m.name.split("/")
            sid = parts[-2]
            if sid != cur:
                if cur is not None:
                    yield cur, start, buf
                cur, start, buf = sid, base_offset + m.offset, []
            buf.append((parts[-1][:-4], tf.extractfile(m).read()))
        if cur is not None:
            yield cur, start, buf


# ----------------------------------------------------------------- worker
def process_series(sid: str, items: list[tuple[str, bytes]], slope: float, intercept: float,
                   size: int = IMG_SIZE, quality: int = JPEG_QUALITY):
    """Decode, order, convert to HU, crop + window + resize, JPEG-encode.

    Returns (series_id, [(stem, jpeg_bytes)], [error strings]).
    """
    errors, stems, hus = [], [], []
    for stem, b in sorted(items, key=lambda x: int(x[0][2:8])):
        try:
            raw = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise ValueError("decode failed")
            if raw.ndim == 3:
                raw = raw[..., 0]
            stems.append(stem)
            hus.append(to_hu(raw, slope, intercept))
        except Exception as e:  # keep going; a missing slice is filtered later
            errors.append(f"{sid}/{stem}: {e}")
    if not hus:
        return sid, [], errors
    shape = collections.Counter(h.shape for h in hus).most_common(1)[0][0]
    hus = [h if h.shape == shape else cv2.resize(h, (shape[1], shape[0])) for h in hus]
    imgs = preprocess_series(hus, size)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality,
              cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    out = []
    for stem, img in zip(stems, imgs):
        ok, enc = cv2.imencode(".jpg", img, params)
        out.append((stem, enc.tobytes()))
    return sid, out, errors


# ----------------------------------------------------------------- shards
class ShardWriter:
    def __init__(self, work_dir: str, index: int):
        self.path = os.path.join(work_dir, f"shard_{index:05d}.tar")
        self.tf = tarfile.open(self.path, "w")
        self.size = 0
        self.n_series = 0
        self.n_slices = 0

    def add(self, sid: str, files: list[tuple[str, bytes]]):
        for stem, data in files:
            ti = tarfile.TarInfo(f"{sid}/{stem}.jpg")
            ti.size = len(data)
            ti.mtime = 0
            self.tf.addfile(ti, io.BytesIO(data))
            self.size += len(data) + 512
        self.n_series += 1
        self.n_slices += len(files)

    def close(self) -> str:
        self.tf.close()
        return self.path


def publish(path: str, hf_repo: str | None, out_dir: str | None):
    name = os.path.basename(path)
    if hf_repo:
        from huggingface_hub import HfApi
        for attempt in range(5):
            try:
                HfApi().upload_file(path_or_fileobj=path, path_in_repo=f"shards/{name}",
                                    repo_id=hf_repo, repo_type="dataset")
                break
            except Exception as e:
                if attempt == 4:
                    raise
                print(f"upload failed ({e}); retrying", flush=True)
                time.sleep(10 * (attempt + 1))
        os.remove(path)
    elif out_dir:
        os.makedirs(out_dir, exist_ok=True)
        os.replace(path, os.path.join(out_dir, name))


# ----------------------------------------------------------------- driver
def load_rescale(csv_path: str) -> dict[str, tuple[float, float]]:
    df = pd.read_csv(csv_path)
    return {r.series_id: (float(r.rescale_slope), float(r.rescale_intercept)) for r in df.itertuples()}


def run_once(args, st: State, rescale) -> None:
    stream = open_stream(args.source, st.next_offset)
    writer = ShardWriter(args.work_dir, st.next_shard)
    pending: collections.deque = collections.deque()
    t0, s0 = time.time(), st.n_series
    max_inflight = args.workers * 4
    seen = 0

    def flush_shard(next_offset: int | None):
        nonlocal writer
        path = writer.close()
        n_series, n_slices = writer.n_series, writer.n_slices
        if n_series:
            publish(path, args.hf_repo, args.out_dir)
        else:
            os.remove(path)
        st.n_series += n_series
        st.n_slices += n_slices
        if n_series:
            st.next_shard += 1
        if next_offset is None:
            st.done = True
        else:
            st.next_offset = next_offset
        save_state(args.state, st)
        rate = (st.n_series - s0) / max(time.time() - t0, 1e-6) * 3600
        print(f"[shard {st.next_shard - 1:05d}] series {st.n_series}/{TOTAL_SERIES} "
              f"slices {st.n_slices} offset {st.next_offset / SOURCE_TOTAL_BYTES:.1%} "
              f"~{rate:.0f} series/h", flush=True)
        if not st.done:
            writer = ShardWriter(args.work_dir, st.next_shard)

    def drain_one():
        start, fut = pending.popleft()
        sid, files, errors = fut.result()
        if errors:
            with open(os.path.join(args.work_dir, "errors.txt"), "a") as f:
                f.write("\n".join(errors) + "\n")
        if writer.size >= args.shard_mb * 2**20:
            flush_shard(start)
        writer.add(sid, files)

    with ProcessPoolExecutor(args.workers) as ex:
        for sid, start, items in iter_series(stream, st.next_offset):
            if sid not in rescale:
                print(f"skip {sid}: no rescale values", flush=True)
                continue
            if args.limit_series and seen >= args.limit_series:
                # stop early (testing): everything before `start` is written
                while pending:
                    drain_one()
                flush_shard(start)
                return
            seen += 1
            pending.append((start, ex.submit(process_series, sid, items, *rescale[sid])))
            while len(pending) >= max_inflight:
                drain_one()
        while pending:
            drain_one()
    flush_shard(None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default=HF_SOURCE_TAR_URL, help="URL or local path of images.tar")
    p.add_argument("--rescale-csv", default=None, help="rescale_values.csv (downloaded if omitted)")
    p.add_argument("--state", required=True, help="progress JSON (put it on Google Drive)")
    p.add_argument("--work-dir", default="/content/shards_tmp")
    p.add_argument("--hf-repo", default=None, help="upload shards to this HF dataset repo")
    p.add_argument("--out-dir", default=None, help="if no --hf-repo: move shards here")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    p.add_argument("--shard-mb", type=int, default=512)
    p.add_argument("--limit-series", type=int, default=0, help="stop after N series (testing)")
    p.add_argument("--max-retries", type=int, default=50)
    args = p.parse_args(argv)
    if not args.hf_repo and not args.out_dir:
        p.error("give --hf-repo or --out-dir")
    if args.out_dir and os.path.abspath(args.out_dir) == os.path.abspath(args.work_dir):
        p.error("--out-dir must differ from --work-dir")
    os.makedirs(args.work_dir, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # keep the Colab log readable

    if args.rescale_csv is None:
        from huggingface_hub import hf_hub_download
        args.rescale_csv = hf_hub_download(HF_SOURCE_REPO, "rescale_values.csv", repo_type="dataset")
    rescale = load_rescale(args.rescale_csv)

    if args.hf_repo:
        from huggingface_hub import HfApi
        HfApi().create_repo(args.hf_repo, repo_type="dataset", private=True, exist_ok=True)

    st = load_state(args.state)
    if st.img_size and st.img_size != IMG_SIZE:
        raise SystemExit(f"state file was written at {st.img_size}px but IMG_SIZE is {IMG_SIZE}; "
                         "use a new --state file and a new --hf-repo")
    st.img_size = IMG_SIZE
    retries = 0
    while not st.done:
        try:
            run_once(args, st, rescale)
            if args.limit_series:
                break
        except STREAM_ERRORS as e:
            retries += 1
            if retries > args.max_retries:
                raise
            print(f"stream error ({type(e).__name__}: {e}); resuming from offset "
                  f"{st.next_offset} in 15 s (retry {retries})", flush=True)
            for f in os.listdir(args.work_dir):  # drop the half-written shard
                if f.startswith("shard_"):
                    os.remove(os.path.join(args.work_dir, f))
            time.sleep(15)
    print("done" if st.done else "stopped", asdict(st), flush=True)


if __name__ == "__main__":
    main()
