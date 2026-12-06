"""Small data commands.

  python -m ich.data_tools make-meta --out metadata.csv [--hf-repo user/ich-rsna-384]
      build slice metadata (labels, order, patient split); optionally upload it.

  python -m ich.data_tools fetch --hf-repo user/ich-rsna-384 --dest /content/data
      download shards + metadata from your HF repo and unpack to <dest>/images.
"""
from __future__ import annotations

import argparse
import glob
import os
import tarfile
from concurrent.futures import ThreadPoolExecutor

from .config import HF_SOURCE_REPO
from .meta import build_metadata


def make_meta(args):
    from huggingface_hub import HfApi, hf_hub_download
    src = hf_hub_download(HF_SOURCE_REPO, "slice_labels.csv", repo_type="dataset")
    df = build_metadata(src)
    df.to_csv(args.out, index=False)
    print(df.split.value_counts().to_string())
    if args.hf_repo:
        api = HfApi()
        api.create_repo(args.hf_repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=args.out, path_in_repo="metadata.csv",
                        repo_id=args.hf_repo, repo_type="dataset")
        print("uploaded metadata.csv to", args.hf_repo)


def _extract(path, dest):
    with tarfile.open(path) as tf:
        tf.extractall(dest, filter="data")
    os.remove(path)
    return path


def fetch(args):
    from huggingface_hub import snapshot_download
    os.makedirs(args.dest, exist_ok=True)
    snapshot_download(args.hf_repo, repo_type="dataset", local_dir=args.dest,
                      allow_patterns=["metadata.csv", "shards/*.tar"], max_workers=8)
    img = os.path.join(args.dest, "images")
    os.makedirs(img, exist_ok=True)
    shards = sorted(glob.glob(os.path.join(args.dest, "shards", "*.tar")))
    with ThreadPoolExecutor(4) as ex:
        for i, p in enumerate(ex.map(lambda s: _extract(s, img), shards), 1):
            print(f"unpacked {i}/{len(shards)} {os.path.basename(p)}", flush=True)
    print("series dirs:", len(os.listdir(img)))


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make-meta"); a.add_argument("--out", required=True); a.add_argument("--hf-repo")
    b = sub.add_parser("fetch"); b.add_argument("--hf-repo", required=True); b.add_argument("--dest", required=True)
    args = p.parse_args(argv)
    {"make-meta": make_meta, "fetch": fetch}[args.cmd](args)


if __name__ == "__main__":
    main()
