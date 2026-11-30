"""Compaction at horizon re-entry, from the precise production of the ball solver.

Each chunk directory of data/precise/<scenario> holds, for Nsim histories and nk radii L_j,

    *_dC.bin    delta^(C)(L_j, t_j), each radius read at its own re-entry time t_j
    *_prof.bin  delta^(C)(L_j, t_i), radius j read at the re-entry time of radius i
    *_meta.txt  Nsim, nk and the list of (k_j, t_j)

The linear compaction is C_lin(L, t) = (calH(t) L)^2 delta^(C)(L, t). Since calH(t_i) =
1/L_i, the profile at the single time t_i is C_lin(L_j, t_i) = (L_j/L_i)^2 prof[j][i].

ratios_for_beta() locates the collapse scale L_max, the maximum of the non-linear
compaction over the radii that re-enter the horizon (L calH_max >= 1, Eq. (eq:Lmax_def)),
measures q on the non-linear profile at that time, and forms delta^(C)/delta_c with the
linear threshold of deltapt.threshold.
"""
import glob
import os

import numpy as np

from deltapt.background import averageevolution
from deltapt.threshold import F_W, delta_c_of_q, lin_from_nl, q_from_profile


def load_chunks(root, beta):
    """All chunks of one rate under root, concatenated. Returns (L, t_eval, dC, prof)."""
    dirs = sorted(glob.glob(os.path.join(root, "b%.1f_c*" % beta)) +
                  glob.glob(os.path.join(root, "b%.1f_d*" % beta)) +
                  glob.glob(os.path.join(root, "b%.1f_e*" % beta)))
    dC, prof, L, tev = [], [], None, None
    for d in dirs:
        stems = [f[:-len("_prof.bin")] for f in glob.glob(os.path.join(d, "*_prof.bin"))]
        if not stems:
            continue
        stem = stems[-1]
        meta, ks, tv = {}, [], []
        for line in open(stem + "_meta.txt"):
            p = line.split()
            if not p:
                continue
            if p[0] == "k" and len(p) >= 4:
                ks.append(float(p[2]))
                tv.append(float(p[3]))
            elif len(p) >= 2:
                meta[p[0]] = p[1]
        n, nk = int(meta["Nsim"]), int(meta["nk"])
        dC.append(np.fromfile(stem + "_dC.bin").reshape(n, nk))
        prof.append(np.fromfile(stem + "_prof.bin").reshape(n, nk, nk))
        L = 1.0 / np.array(ks)
        tev = np.array(tv)
    if not dC:
        return None
    return L, tev, np.concatenate(dC), np.concatenate(prof)


def calH_max_of_beta(beta):
    """Maximum over t of calH = aH on the solver's background, in units H_* = 1."""
    tmin, dt = -4.0, 104.0 / 56800.0
    bg = averageevolution(tmin, int((30.0 - tmin) / dt), dt, float(beta))
    return float(np.max(bg["a"] * bg["H"]))


def ratios_for_beta(L, tev, dC, prof, f=F_W, cc_of_q=delta_c_of_q, calH_max=None):
    """Per-history collapse scale, shape, threshold and ratio delta^(C)/delta_c.

    f and cc_of_q are the radiation-fluid values used for both scenarios. With calH_max given, radii that never
    leave the horizon (L calH_max < 1) are excluded from the search for L_max. Histories
    whose maximum sits on one of the two outermost radii at either end are dropped,
    since their curvature, hence q, is not measured.

    Returns a dict of arrays over the kept histories (ratio, q, dc, Cc, C, Lmax) and the
    counts n_tot and n_interior.
    """
    n, nk = dC.shape
    C_nl_diag = dC * (1.0 - dC / (4.0 * f))
    if calH_max is None:
        lo = 0
        idx = np.nanargmax(C_nl_diag, axis=1)
    else:
        reenter = np.asarray(L, float) * float(calH_max) >= 1.0
        if not np.all(reenter[np.argmax(reenter):]):
            raise SystemExit("re-entering radii are not contiguous")
        lo = int(np.argmax(reenter))
        idx = lo + np.nanargmax(C_nl_diag[:, lo:], axis=1)
    interior = (idx >= lo + 2) & (idx <= nk - 3)

    out = {k: [] for k in ("ratio", "q", "dc", "Cc", "C", "Lmax")}
    for a in range(n):
        if not interior[a]:
            continue
        i = idx[a]
        C_lin = (L / L[i]) ** 2 * prof[a, :, i]          # profile at the time t_L = tev[i]
        if not np.all(np.isfinite(C_lin[max(0, i - 4):i + 5])):
            continue
        r_m = L[i]
        # q is defined on the non-linear compaction, Eq. (eq:q_shape)
        q = q_from_profile(L, C_lin * (1.0 - C_lin / (4.0 * f)), r_m)
        if not np.isfinite(q) or q <= 0:
            continue
        Cc = float(cc_of_q(q))                   # non-linear threshold
        dc = float(lin_from_nl(Cc, f))           # its linear counterpart
        if not np.isfinite(dc) or dc <= 0:
            continue
        out["ratio"].append(C_lin[i] / dc)
        out["q"].append(q)
        out["dc"].append(dc)
        out["Cc"].append(Cc)
        out["C"].append(C_lin[i])
        out["Lmax"].append(r_m)
    result = {k: np.array(v) for k, v in out.items()}
    result.update(n_tot=n, n_interior=int(interior.sum()))
    return result
