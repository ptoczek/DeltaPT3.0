"""The factor xi = <[H(t_L)/H_*]^{1/2}> of Eq. (eq:Omega_PBH), measured on the precise samples.

For each history, t_L is the later root of calH(t) = 1/L_max on the background of its
rate (deltapt.background.averageevolution, units H_* = 1 and a(0) = 1), and
xi_i = [H(t_L)/H_*]^{1/2}. xi is the mean of xi_i over the tail that carries the
abundance, ranked by the collapse ratio x. Written per scenario and per rate:

    top1, top5     mean over the top 1% and 5% in x (top1 is the one the figures use)
    collapsing     mean over the histories with x >= 1, None when there are none
    n_collapsing   their number
    median_all     median over every history

Inputs: data/reduced/precise_{A,B}.json. Run: python pipeline/xi_tail.py [--out DIR]
"""
import argparse
import json

import numpy as np

from deltapt.background import averageevolution
from deltapt.files import data_path, load_json, output_dir
from deltapt.survival import RATES

# the solver's time grid: t from -4 to 30 in steps dt = (100 - tmin)/56800
TMIN, DT = -4.0, 104.0 / 56800.0
JTMAX = int((30.0 - TMIN) / DT)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: data/reduced)")
    args = parser.parse_args()

    precise = {s: load_json("reduced", f"precise_{s}.json") for s in ("A", "B")}
    out = {"A": {}, "B": {}}
    for beta in RATES:
        bg = averageevolution(TMIN, JTMAX, DT, float(beta))
        calH = bg["a"] * bg["H"]
        im = int(np.argmax(calH))
        # calH falls monotonically after its maximum, which fixes the later root
        t, cH, H = bg["t"][im:], calH[im:], bg["H"][im:]
        for s in ("A", "B"):
            entry = precise[s][str(beta)]
            x = np.asarray(entry["ratio"], float)
            L = np.asarray(entry["Lmax"], float)
            tL = np.interp(-1.0 / L, -cH, t)
            xi = np.sqrt(np.interp(tL, t, H))
            order = np.argsort(x)[::-1]

            def top(fraction):
                return float(np.mean(xi[order[:max(1, int(fraction * x.size))]]))

            collapsing = xi[x >= 1.0]
            out[s][str(beta)] = dict(
                top1=top(0.01), top5=top(0.05),
                collapsing=float(np.mean(collapsing)) if collapsing.size else None,
                n_collapsing=int(collapsing.size), median_all=float(np.median(xi)))

    path = output_dir(args.out or data_path("reduced")) / "xi_tail.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
