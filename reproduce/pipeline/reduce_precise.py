"""Reduce the precise production to one record per history (precise_A.json, precise_B.json).

For every rate beta/H_* = 3 to 8 and both scenarios, the raw chunks of data/precise are
reduced by deltapt.compaction.ratios_for_beta: collapse scale L_max over the re-entering
radii, Eq. (eq:Lmax_def), shape q of the profile at t_L, Eq. (eq:q_shape), fluid
threshold C_c, Eq. (eq:egs_threshold), its linear image delta_c, Eq. (eq:dc_linear), and
the ratio x = delta/delta_c, Eq. (eq:ratio_def).

Each rate holds the arrays ratio, dc, C (the linear compaction delta at L_max), Lmax, q
and Cc over the usable histories, and two counts. n_tot is the number of histories run,
the denominator of every survival function. n_int is the number whose maximum is interior.

Inputs: data/precise/{A,B}. Run: python pipeline/reduce_precise.py [--out DIR]
"""
import argparse
import json

from deltapt.compaction import calH_max_of_beta, load_chunks, ratios_for_beta
from deltapt.files import DATA, data_path, output_dir

RATES = (3, 4, 5, 6, 7, 8)


def reduce_scenario(scenario):
    records = {}
    for beta in RATES:
        L, t_eval, dC, prof = load_chunks(str(data_path("precise", scenario)), beta)
        calH_max = calH_max_of_beta(beta)
        R = ratios_for_beta(L, t_eval, dC, prof, calH_max=calH_max)
        print("scenario %s, beta/H = %d: %d histories, %d interior, %d usable"
              % (scenario, beta, R["n_tot"], R["n_interior"], R["ratio"].size))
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
    out = output_dir(args.out)
    for scenario in ("A", "B"):
        path = out / ("precise_%s.json" % scenario)
        with open(path, "w") as f:
            json.dump(reduce_scenario(scenario), f)
        print("wrote", path)


if __name__ == "__main__":
    main()
