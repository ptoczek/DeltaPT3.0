"""The ten histories with the largest compaction peak, per scenario and rate (largest_peaks.json).

For scenarios A and B at beta/H_* = 3 and 6, every history of the precise production is
reduced as in deltapt.compaction.ratios_for_beta. The collapse scale L_max is the maximum
of the non-linear compaction C(L, t_L) over the re-entering radii, Eq. (eq:Lmax_def), and
it must be interior. The history is kept if the peak C(L_max) is an overdensity, C > 0.
The ten kept histories with the largest C(L_max) are written with

    C      C(L, t_L) at every radius L, each ball at its own re-entry time t_L
    L_max  the collapse scale
    C_max  the peak, C at L_max on the profile at the single time t_L of L_max
    q, Cc  shape of that profile, Eq. (eq:q_shape), and its threshold, Eq. (eq:egs_threshold)

and the radius grid L, shared by all histories of a rate. The figures compaction_betascan
and letter_compaction draw them.

Inputs: data/precise/{A,B}. Run: python pipeline/largest_peaks.py [--out DIR]
"""
import argparse
import json

import numpy as np

from deltapt.compaction import calH_max_of_beta, load_chunks
from deltapt.files import DATA, data_path, output_dir
from deltapt.threshold import F_W, delta_c_of_q, q_from_profile

RATES = (3, 6)
NTOP = 10


def largest_peaks(scenario, beta):
    L, t_eval, dC, prof = load_chunks(str(data_path("precise", scenario)), beta)
    nk = dC.shape[1]
    # Non-linear compaction of every ball at its own horizon crossing, Eq. (eq:compaction_nl).
    # At t_L the linear compaction is delta^(C) itself, since calH(t_L) L = 1.
    C_diag = dC * (1.0 - dC / (4.0 * F_W))
    lo = int(np.argmax(L * calH_max_of_beta(beta) >= 1.0))     # first re-entering radius
    idx = lo + np.nanargmax(C_diag[:, lo:], axis=1)
    interior = (idx >= lo + 2) & (idx <= nk - 3)

    kept = []
    for a in np.where(interior)[0]:
        i = int(idx[a])
        # profile at the single time t_L of L_max, see deltapt.compaction
        C_lin = (L / L[i]) ** 2 * prof[a, :, i]
        if not np.all(np.isfinite(C_lin[max(0, i - 4):i + 5])):
            continue
        C_prof = C_lin * (1.0 - C_lin / (4.0 * F_W))
        if not (np.isfinite(C_prof[i]) and C_prof[i] > 0.0):     # overdensities only
            continue
        kept.append((C_diag[a], C_prof, i))

    order = np.argsort(np.array([C_prof[i] for _, C_prof, i in kept]))[::-1][:NTOP]
    top = []
    for k in order:
        diag, C_prof, i = kept[k]
        q = q_from_profile(L, C_prof, L[i])
        top.append(dict(C=[float(v) for v in diag], L_max=float(L[i]),
                        C_max=float(C_prof[i]), q=float(q), Cc=float(delta_c_of_q(q))))
    print("scenario %s, beta/H = %d: %d usable histories, largest peak %.3f"
          % (scenario, beta, len(kept), top[0]["C_max"]))
    return dict(L=[float(v) for v in L], top=top)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(DATA / "reduced"),
                        help="output folder (default: data/reduced)")
    args = parser.parse_args()
    result = {scenario: {str(beta): largest_peaks(scenario, beta) for beta in RATES}
              for scenario in ("A", "B")}
    path = output_dir(args.out) / "largest_peaks.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
