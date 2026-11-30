"""Ball-averaged profiles of the beta/H_* = 5 catalogue run.

The solver evolves one nucleation history on a nested family of balls D_L centred on a
common point, and writes the ball averages <X>_L(t) for every radius L of its grid to

    profile_<tag>_<cstar>.dat     columns  t L k deltaC q F Pi phi psi LaplPi dp

with one block of rows per radius (k = 1/L). tag is the closure, A (eq:sysA) or B
(eq:sysB). Both closures read the same catalogue, so F is the same in the two files.

data/catalogue keeps about 500 rows per radius. data/catalogue/dense keeps every step of
the solver, 35 times finer in t, for the same history.
"""
import numpy as np

from deltapt.files import data_path

PROFILE_COLUMNS = ("t", "L", "k", "deltaC", "q", "F", "Pi", "phi", "psi", "LaplPi", "dp")


def load_profile(tag="A", cstar="g1692999", folder="catalogue"):
    """Profile table as a dict of [n_L, n_t] arrays, one per column, with L ascending.

    Also returns Lg (the radius grid), t1 (the common time grid), nL and nt.
    folder is "catalogue" for the thinned tables or "catalogue/dense" for the dense ones.
    """
    table = np.loadtxt(data_path(*folder.split("/"), f"profile_{tag}_{cstar}.dat"))
    nL = len(np.unique(table[:, 1]))
    nt = table.shape[0] // nL
    prof = {c: table[:, i].reshape(nL, nt) for i, c in enumerate(PROFILE_COLUMNS)}
    order = np.argsort(prof["L"][:, 0])
    for c in PROFILE_COLUMNS:
        prof[c] = prof[c][order]
    prof["Lg"] = prof["L"][:, 0].copy()
    prof["t1"] = prof["t"][0].copy()
    prof["nL"], prof["nt"] = nL, nt
    return prof
