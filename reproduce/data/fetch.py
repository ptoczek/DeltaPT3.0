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
    "deltapt3_figure_data.tar.gz": "907db17c7991b06bd9964c0b6746499a518fd23e663523ec76900e6bb7d96bba",
    "deltapt3_raw_production.tar.gz": "12708304e1491f323dd309d44cc0061e9a242717d10f6f8dcab592434c1f6721",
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
