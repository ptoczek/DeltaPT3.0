"""1/calH_max per rate, from the chunk metadata of the precise scenario B production.

calH_max is the largest comoving Hubble rate aH reached during the transition, so
L calH_max = 1 is the smallest radius that re-enters the horizon. The solver does not
store it, but its grid of radii brackets it. Each *_meta.txt lists the radii as
wavenumbers k = 1/L with their evaluation times t. A radius with k < calH_max is read at
its re-entry, calH(t) = k. A radius with k > calH_max never re-enters, and all such radii
share one evaluation time. calH_max therefore lies between the smallest of these pinned
k and the largest re-entering one. The geometric midpoint of that bracket is written.
The bracket is one step of the grid, about 5 percent wide.

All chunks of one rate share the same grid, which is checked.

Inputs: data/precise/B/*/*_meta.txt. Output: data/reduced/inv_calH_max.json.
Run: python pipeline/inv_calH_max.py [--out DIR]
"""
import argparse
import json

import numpy as np

from deltapt.files import DATA, data_path, output_dir


def read_grid(meta_path):
    """(beta, k, t) of one chunk: its rate, and the wavenumbers and evaluation times."""
    beta, k, t = None, [], []
    for line in open(meta_path):
        p = line.split()
        if not p:
            continue
        if p[0] == "beta":
            beta = int(round(float(p[1])))
        elif p[0] == "k" and len(p) >= 4:
            k.append(float(p[2]))
            t.append(float(p[3]))
    return beta, tuple(k), tuple(t)


def inv_calH_max_from_grid(k, t):
    """1/calH_max as the geometric midpoint between the smallest pinned k and the largest
    re-entering one."""
    k = np.asarray(k, float)
    order = np.argsort(-k)
    k, t = k[order], np.asarray(t, float)[order]
    pinned = np.isclose(t, t[0], rtol=1e-12)     # the largest k never re-enters
    n = int(pinned.sum())
    if n == 0 or n >= k.size:
        raise SystemExit("calH_max is not bracketed by the grid")
    return 1.0 / np.sqrt(k[n - 1] * k[n])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None,
                        help="output folder (default: data/reduced)")
    args = parser.parse_args()

    grids = {}
    for meta in sorted(data_path("precise", "B").glob("b*/*_meta.txt")):
        beta, k, t = read_grid(meta)
        if grids.setdefault(beta, (k, t)) != (k, t):
            raise SystemExit("chunks of beta/H = %d use different grids" % beta)

    result = {str(beta): float(inv_calH_max_from_grid(*grids[beta]))
              for beta in sorted(grids)}
    path = output_dir(args.out or DATA / "reduced") / "inv_calH_max.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
