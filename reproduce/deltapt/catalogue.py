"""The nucleation history of the beta/H_* = 5 global catalogue, and the ball drawn on it.

data/catalogue/catalogue_A_<cstar>.dat lists every bubble of one history that nucleates
within the sampling radius RMAX of a fixed centre, as two columns,

    eta_nuc   conformal nucleation time, in the convention of RefBackground.eta
    d         comoving distance of the nucleation site from the centre.

Both closures, A and B, are run on this one list. A bubble with d > L first reaches the
ball D_L at eta_nuc + (d - L), Eq. (eq:eta_entry), with R = eta - eta_nuc from
Eq. (eq:Rapprox).

Figures sigmagamma_avg, nucleation_statistics and background_and_perturbations draw the
same ball, L_BALL. They name its bubbles by their rank j in order of arrival at D_L,
Eq. (eq:eta_entry), in the colours RANK_COLORS.
"""
import numpy as np

from deltapt.files import data_path

CSTAR = "g1692999"

# Radius of the profile grid nearest to L = 1.054, so L calH_max = 1.90.
L_BALL = 1.03219404

# Ranks of the distributions of nucleation_statistics, in half-decade steps up to
# j_c = 100, the number of bubbles the solver tracks one by one (deltapt.background.JCAP).
RANKS = (1, 3, 10, 30, 100)

# Walls of sigmagamma_avg (b). On L_BALL, j = 1 and 3 nucleate outside D_L and j = 5
# (the first to nucleate inside), 18 and 100 inside. The inside ones are the
# nucleations marked in background_and_perturbations.
WALLS = (1, 3, 5, 18, 100)
WALLS_INSIDE = (5, 18, 100)

# Indigo to orchid, darkest for the first rank, one step per entry of RANKS or WALLS.
# The rate and the collapse scale already own the two ramps of deltapt.colors, so the
# rank gets a third family, monotone in lightness.
RANK_COLORS = ("#261A5E", "#4A2C94", "#7740AE", "#A653B4", "#CC7BC0")

C_LINE = "0.35"            # grey of the t_max, t_L and d_j = L lines


def load_catalogue(cstar=CSTAR):
    """(eta_nuc, d) of every bubble of the history."""
    cat = np.loadtxt(data_path("catalogue", f"catalogue_A_{cstar}.dat"))
    return cat[:, 0], cat[:, 1]


def arrival_eta(eta_nuc, d, L):
    """Conformal time at which each bubble first reaches D_L, Eq. (eq:eta_entry)."""
    return eta_nuc + np.maximum(d - L, 0.0)


def t_max(bg):
    """Time of the largest comoving Hubble rate calH = aH, Eq. (eq:tmax_def)."""
    return float(bg.t[np.argmax(bg.calH)])


def t_reentry(bg, L):
    """Horizon re-entry of the radius L, L calH(t_L) = 1, Eq. (eq:tL_general).

    L calH rises to its maximum and falls again, so it crosses 1 twice. Re-entry is the
    later crossing, on the falling branch.
    """
    i0 = int(np.argmax(bg.calH))
    u = L * bg.calH[i0:]
    return float(np.interp(1.0, u[::-1], bg.t[i0:][::-1]))
