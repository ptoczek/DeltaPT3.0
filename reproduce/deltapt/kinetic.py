"""Ball-averaged profiles of the beta/H_* = 5 catalogue run.

The solver evolves one nucleation history on a nested family of balls D_L centred on a
common point, and writes the ball averages <X>_L(t) for every radius L of its grid to

    profile_<tag>_<cstar>.dat     columns  t L k deltaC q F Pi phi psi LaplPi dp [Sv]

with one block of rows per radius (k = 1/L). tag is the closure, A (eq:sysA) or B
(eq:sysB). Both closures read the same catalogue, so F is the same in the two files.

The dense tables carry a twelfth column, Sv, the momentum-flux source of delta rho^(C) in
Eq. (eq:contCG), Sv = -(rho + p) <nabla^2 v>_L/(a calH). In scenario B it includes the
plasma flux L^-2 <q_pl>_L/a of Eq. (eq:sysB).

data/catalogue keeps about 500 rows per radius. data/catalogue/dense keeps every step of
the solver, 35 times finer in t, for the same history on the one radius L_BALL.
"""
import numpy as np

from deltapt.files import data_path

PROFILE_COLUMNS = ("t", "L", "k", "deltaC", "q", "F", "Pi", "phi", "psi", "LaplPi", "dp")
OPTIONAL_COLUMNS = ("Sv",)      # read when the table has it (the dense tables)


def load_profile(tag="A", cstar="g1692999", folder="catalogue"):
    """Profile table as a dict of [n_L, n_t] arrays, one per column, with L ascending.

    Also returns Lg (the radius grid), t1 (the common time grid), nL and nt.
    folder is "catalogue" for the thinned tables or "catalogue/dense" for the dense ones.
    """
    table = np.loadtxt(data_path(*folder.split("/"), f"profile_{tag}_{cstar}.dat"))
    nL = len(np.unique(table[:, 1]))
    nt = table.shape[0] // nL
    columns = (PROFILE_COLUMNS + OPTIONAL_COLUMNS)[:table.shape[1]]
    prof = {c: table[:, i].reshape(nL, nt) for i, c in enumerate(columns)}
    order = np.argsort(prof["L"][:, 0])
    for c in columns:
        prof[c] = prof[c][order]
    prof["Lg"] = prof["L"][:, 0].copy()
    prof["t1"] = prof["t"][0].copy()
    prof["nL"], prof["nt"] = nL, nt
    return prof


def ball_perturbations(prof, iL, bg):
    """The perturbations of panel (b) of fig:bkg_and_pert on the ball iL of a profile table.

    bg is the RefBackground of the run. Returns the profile times and a dict of

        dC     delta^(C)
        R      Psi - calH q/(rho + p), Eq. (eq:R_def)
        phi    Phi
        Pi     <Pi>_L
        q      calH <q>_L/rho
        lapv   (1 + w) <nabla^2 v>_L/calH^2
        lapPi  2 (1 + w) <nabla^2 Pi>_L/calH^2

    The last two are the sources of delta^(C) per e-fold, since Eq. (eq:contCG) reads
    d delta^(C)/dN = 3 w delta^(C) + (1 + w)(2 <nabla^2 Pi>_L - <nabla^2 v>_L)/calH^2.
    q and the sources are normalised by rho, not by the rho + p of Eq. (eq:vPi_decomp),
    which vanishes in vacuum domination.

    Solver columns: Pi is (rho + p) <Pi>_L/calH^2, the combination in Phi = Psi - 8 pi a^2 Pi,
    LaplPi is (rho + p) <nabla^2 Pi>_L/calH^2 in the same way, and Sv is
    -(rho + p) <nabla^2 v>_L/(a calH). rho + p = 4 rho_R/3, since the vacuum has rho + p = 0.
    """
    t = prof["t1"]
    a = np.interp(t, bg.t, bg.a)
    calH = np.interp(t, bg.t, bg.calH)
    rhoR = np.interp(t, bg.t, bg.rhoR)
    rhoV = np.interp(t, bg.t, bg.rhoV0 * bg.F)
    rho, rp = rhoR + rhoV, 4.0 * rhoR / 3.0
    out = {"dC": prof["deltaC"][iL],
           "R": prof["psi"][iL] - calH * prof["q"][iL] / rp,
           "phi": prof["phi"][iL],
           "Pi": prof["Pi"][iL] * calH ** 2 / rp,
           "q": calH * prof["q"][iL] / rho,
           "lapPi": 2.0 * prof["LaplPi"][iL] / rho}
    if "Sv" in prof:
        out["lapv"] = -a * prof["Sv"][iL] / (calH * rho)
    return t, out
