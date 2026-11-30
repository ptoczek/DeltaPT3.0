"""Gather the fast samples of delta^(C) into one reduced file per scenario.

The fast production stores, for each scenario and each rate beta/H_* = 3..8, 64 chunks
of 15625 histories, data/fast/<S>/b<beta>/c###/*_dC.bin, one float64 per history: the
linear comoving density contrast on the ball (L calH_max)^-1 = 0.8, read at its own
horizon crossing. Scenarios A and B replay the same histories.

For each scenario this writes fast_<S>.npz with, per rate,
    dC_<beta>   the finite values, float64, sorted in descending order
    n_<beta>    [finite, non-finite, all, chunks]
A rate with a chunk missing is refused, so a partial download cannot pass for the full
sample.

Inputs: data/fast/{A,B}. Run: python pipeline/collect_fast.py [--out DIR]
"""
import argparse

import numpy as np

from deltapt.files import data_path, output_dir
from deltapt.survival import RATES

CHUNKS = 64                  # chunks per rate in the fast production


def collect(scenario):
    arrays = {}
    for beta in RATES:
        files = sorted(data_path("fast", scenario, f"b{beta}").glob("c*/*_dC.bin"))
        if len(files) != CHUNKS:
            raise SystemExit(f"scenario {scenario}, beta/H = {beta}: {len(files)} chunks, "
                             f"expected {CHUNKS}")
        x = np.concatenate([np.fromfile(f, dtype=np.float64) for f in files])
        ok = np.isfinite(x)
        arrays[f"dC_{beta}"] = np.sort(x[ok])[::-1]
        arrays[f"n_{beta}"] = np.array([ok.sum(), (~ok).sum(), x.size, len(files)],
                                       dtype=np.int64)
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None,
                        help="output folder (default: data/reduced)")
    args = parser.parse_args()
    out = output_dir(args.out or data_path("reduced"))
    for scenario in ("A", "B"):
        path = out / f"fast_{scenario}.npz"
        np.savez(path, **collect(scenario))
        print("wrote", path)


if __name__ == "__main__":
    main()
