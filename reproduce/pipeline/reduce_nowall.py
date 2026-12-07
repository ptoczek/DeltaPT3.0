"""Reduce the walls-off runs of scenario B (precise_nowall_B.json), for Fig. fig:survival.

The walls-off runs are the precise production of scenario B (same histories, seeds,
radii and J_budget) with PTL_NOWALL=1, which sets the wall sources <lap v>, <lap Pi>,
<Pi> and <v> to zero, late-bubble and constant parts included, so that the plasma
carries all of the momentum q. Scenario A has no plasma, so without the walls its
delta^(C) is zero in every history and it has no walls-off run.

Each rate is reduced exactly as in reduce_precise.py: collapse scale, shape, threshold
and ratio x = delta/delta_c per history, and n_tot, the number of histories run.

Inputs: data/precise_nowall/B/b<beta>_c<chunk>. Run: python pipeline/reduce_nowall.py
"""
import argparse
import glob
import json
import os

from deltapt.compaction import calH_max_of_beta, load_chunks, ratios_for_beta
from deltapt.files import DATA, data_path, output_dir

RATES = (3, 4, 5, 6)


def reduce_nowall():
    root = str(data_path("precise_nowall", "B"))
    records = {}
    for beta in RATES:
        if not glob.glob(os.path.join(root, "b%.1f_c*" % beta)):
            print("beta/H = %d: no run, skipped" % beta)
            continue
        L, t_eval, dC, prof = load_chunks(root, beta)
        R = ratios_for_beta(L, t_eval, dC, prof, calH_max=calH_max_of_beta(beta))
        print("walls off, scenario B, beta/H = %d: %d histories, %d interior, %d usable"
              % (beta, R["n_tot"], R["n_interior"], R["ratio"].size))
        records[str(beta)] = dict(
            ratio=[float(v) for v in R["ratio"]],
            dc=[float(v) for v in R["dc"]],
            C=[float(v) for v in R["C"]],
            Lmax=[float(v) for v in R["Lmax"]],
            q=[float(v) for v in R["q"]],
            Cc=[float(v) for v in R["Cc"]],
            n_tot=int(R["n_tot"]),
            n_int=int(R["n_interior"]))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(DATA / "reduced"),
                        help="output folder (default: data/reduced)")
    args = parser.parse_args()
    path = output_dir(args.out) / "precise_nowall_B.json"
    with open(path, "w") as f:
        json.dump(reduce_nowall(), f)
    print("wrote", path)


if __name__ == "__main__":
    main()
