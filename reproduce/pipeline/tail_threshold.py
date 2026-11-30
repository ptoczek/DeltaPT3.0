"""Mean threshold of the histories closest to collapse (tail_threshold_A.json, _B.json).

The fast estimate gives every history of a rate one threshold, delta_c -> bar delta_c in
Eq. (eq:fast_subs). The abundance is carried by the upper tail of x = delta/delta_c,
Eq. (eq:ratio_def), and delta_c is anticorrelated with delta, so bar delta_c is taken as
the mean of the per-history threshold over the top p percent in x, not as the population
median. The paper uses p = 5. The cuts p = 1 and 10 are kept to show how much the choice
matters.

For each rate the file holds the population medians of delta_c and C_c and of x, the
largest x, and for each cut the number of histories k, the smallest x kept, and the mean
and 16-84 range of delta_c (dc_*) and of C_c (nl_*) over the kept histories.

Inputs: data/reduced/precise_{A,B}.json. Run: python pipeline/tail_threshold.py [--out DIR]
"""
import argparse
import json

import numpy as np

from deltapt.files import DATA, load_json, output_dir

CUTS = (1.0, 5.0, 10.0)      # percent of the histories with the largest x
MAIN_CUT = 5.0               # the cut of Eq. (eq:fast_subs)


def tail_record(rec):
    """Medians of one rate and threshold statistics of its top CUTS percent in x."""
    x = np.asarray(rec["ratio"], float)
    dc = np.asarray(rec["dc"], float)
    nl = np.asarray(rec["Cc"], float)
    order = np.argsort(x)[::-1]
    out = dict(n=int(x.size), n_tot=int(rec["n_tot"]),
               dc_med=float(np.median(dc)), nl_med=float(np.median(nl)),
               x_med=float(np.median(x)), x_max=float(x.max()))
    for p in CUTS:
        k = max(1, int(round(x.size * p / 100.0)))
        top = order[:k]
        out["p%g" % p] = dict(
            k=int(k), x_lo=float(x[top].min()),
            dc_mean=float(dc[top].mean()), nl_mean=float(nl[top].mean()),
            dc_16=float(np.percentile(dc[top], 16)), dc_84=float(np.percentile(dc[top], 84)),
            nl_16=float(np.percentile(nl[top], 16)), nl_84=float(np.percentile(nl[top], 84)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(DATA / "reduced"),
                        help="output folder (default: data/reduced)")
    args = parser.parse_args()
    out = output_dir(args.out)
    for scenario in ("A", "B"):
        precise = load_json("reduced", "precise_%s.json" % scenario)
        rates = {b: tail_record(precise[b]) for b in sorted(precise, key=int)}
        path = out / ("tail_threshold_%s.json" % scenario)
        with open(path, "w") as f:
            json.dump(dict(cuts=list(CUTS), main_cut=MAIN_CUT, rates=rates), f, indent=1)
        print("wrote", path)


if __name__ == "__main__":
    main()
