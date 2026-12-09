#!/usr/bin/env python3
"""Download and verify the datasets used in the paper's experiments.

Covers:
  * cifar_exp -> CIFAR-10 and CIFAR-100 (downloaded + extracted into cifar_exp/data/cifar)
  * hgcn      -> disease_nc, disease_lp, airport (bundled inside hgcn/data/; verified here)

Stdlib-only and idempotent (re-running skips datasets already present).

Usage:
    python download_data.py             # download CIFAR-10/100 and verify HGCN datasets
    python download_data.py --cifar     # only CIFAR-10
    python download_data.py --cifar100  # only CIFAR-100
    python download_data.py --hgcn      # only verify HGCN datasets
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent
CIFAR_DIR = REPO / "cifar_exp" / "data" / "cifar"

CIFAR_SETS = {
    "cifar10": (
        "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        "c58f30108f718f92721af3b95e74349a",
        "cifar-10-batches-py",
        ["batches.meta", "data_batch_1", "data_batch_2", "data_batch_3",
         "data_batch_4", "data_batch_5", "test_batch"],
    ),
    "cifar100": (
        "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
        "eb9058c3a382ffc7106e4002c42a8d85",
        "cifar-100-python",
        ["meta", "train", "test"],
    ),
}

HGCN_DIR = REPO / "hgcn" / "data"
HGCN_DATASETS = {
    "airport": ["airport.p"],
    "disease_lp": ["disease_lp.edges.csv", "disease_lp.feats.npz", "disease_lp.labels.npy"],
    "disease_nc": ["disease_nc.edges.csv", "disease_nc.feats.npz", "disease_nc.labels.npy"],
}


def _md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _fetch(url: str, dest: Path, resume: bool) -> None:
    if shutil.which("curl"):
        cmd = ["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "10"]
        if resume:
            cmd += ["-C", "-"]
        cmd += ["-o", str(dest), url]
        subprocess.run(cmd, check=False)
    else:
        urllib.request.urlretrieve(url, dest)


def _cifar_ready(name: str) -> bool:
    _, _, subdir, files = CIFAR_SETS[name]
    extracted = CIFAR_DIR / subdir
    return extracted.is_dir() and all((extracted / n).exists() for n in files)


def download_cifar(name: str = "cifar10") -> None:
    url, md5, subdir, _ = CIFAR_SETS[name]
    extracted = CIFAR_DIR / subdir
    tar_path = CIFAR_DIR / url.rsplit("/", 1)[-1]
    tag = f"[{name}]"

    if _cifar_ready(name):
        print(f"{tag} already extracted at {extracted} — skipping")
        return
    CIFAR_DIR.mkdir(parents=True, exist_ok=True)

    if not (tar_path.exists() and _md5(tar_path) == md5):
        ok = False
        for resume in (True, False):
            if not resume and tar_path.exists():
                tar_path.unlink()
            print(f"{tag} downloading {url}")
            _fetch(url, tar_path, resume)
            if tar_path.exists() and _md5(tar_path) == md5:
                ok = True
                break
        if not ok:
            sys.exit(f"{tag} ERROR: failed to download valid tarball from {url}")

    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(CIFAR_DIR, filter="data")
    if not _cifar_ready(name):
        sys.exit(f"{tag} ERROR: extraction did not produce the expected files")
    print(f"{tag} ready at {extracted}")


def verify_hgcn() -> None:
    missing_any = False
    for ds, files in HGCN_DATASETS.items():
        miss = [f for f in files if not (HGCN_DIR / ds / f).exists()]
        if miss:
            print(f"[hgcn] {ds}: MISSING {', '.join(miss)}")
            missing_any = True
        else:
            print(f"[hgcn] {ds}: OK ({len(files)} files)")
    if missing_any:
        sys.exit("[hgcn] ERROR: some bundled HGCN datasets are missing.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cifar", action="store_true", help="only CIFAR-10")
    ap.add_argument("--cifar100", action="store_true", help="only CIFAR-100")
    ap.add_argument("--hgcn", action="store_true", help="only verify HGCN datasets")
    args = ap.parse_args()

    do_all = not (args.cifar or args.cifar100 or args.hgcn)
    if args.cifar or do_all:
        download_cifar("cifar10")
    if args.cifar100 or do_all:
        download_cifar("cifar100")
    if args.hgcn or do_all:
        verify_hgcn()


if __name__ == "__main__":
    main()
