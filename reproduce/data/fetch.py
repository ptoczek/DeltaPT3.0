#!/usr/bin/env python3
"""Download the data of the deltaPT 3.0 papers from Zenodo into this folder.

    python data/fetch.py          # figure data, enough for `make figures`
    python data/fetch.py --raw    # also the raw production, needed by `make pipeline`

Each archive is checked against its SHA-256 sum before it is unpacked.
"""
import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path

RECORD = "https://zenodo.org/records/XXXXXXX/files"      # filled in at publication
ARCHIVES = {
    "deltapt3_figure_data.tar.gz": "3af6391aa6b703bc6baa0cbd29c995593ea707ef90c3260285ff14196d7d0e2e",
    "deltapt3_raw_production.tar.gz": "3d4c536180e5049612e312e64fbfad3ddcdce881150f9b8b40593f89f6674b38",
}
HERE = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name):
    archive = HERE / name
    if not archive.exists():
        print("downloading", name)
        urllib.request.urlretrieve(f"{RECORD}/{name}?download=1", archive)
    if sha256(archive) != ARCHIVES[name]:
        raise SystemExit(f"{name}: checksum mismatch, delete it and download again")
    with tarfile.open(archive) as tar:
        # the archives unpack into data/, so extract next to this folder
        tar.extractall(HERE.parent, filter="data")
    print("unpacked", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", action="store_true", help="also fetch the raw production")
    args = parser.parse_args()
    fetch("deltapt3_figure_data.tar.gz")
    if args.raw:
        fetch("deltapt3_raw_production.tar.gz")


if __name__ == "__main__":
    main()
