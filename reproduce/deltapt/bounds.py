"""Bound on the reheating temperature from f_PBH < 1, shared by the two bound figures.

A population with mass fraction beta_PBH makes up the fraction of the dark matter

    f_PBH = NORM0 xi beta_PBH T_reh/GeV,    NORM0 = 2.0e8 / (Omega_DM h^2),

Eq. (eq:Omega_PBH) with g_* = g_*s, where xi = <[H(t_L)/H_*]^{1/2}> is averaged over the
top 1% of the collapse ratio of each scenario and rate (data/reduced/xi_tail.json). At
fixed rate f_PBH grows linearly with T_reh, so f_PBH > 1 above T_reh = 1/(NORM0 xi beta_PBH).

The module also holds the two earlier bounds drawn for comparison (Gouttenoire and
Volansky, Lewicki, Toczek and Vaskonen), the peak mass of the top axis, and the list of
scenario A rates drawn above the computed ones, from the fast arm alone.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.signal import savgol_filter

from deltapt.files import load_json

OMEGA_DM_H2 = 0.12                 # dark-matter density Omega_DM h^2
NORM0 = 2.0e8 / OMEGA_DM_H2        # f_PBH / (xi beta_PBH T_reh/GeV), Eq. (eq:Omega_PBH)
T_BBN = 4e-3                       # GeV, lowest reheating temperature allowed by BBN
# M_* in M_sun at T_reh = 1 GeV and g_* = 100, Eq. (eq:MH_of_L).
M_COEF = 0.05

# The compressed exponential of Eq. (eq:S_comp) is stored under the key "stretched".
FORM = "stretched"
# The four tail continuations of Eq. (eq:tail_forms), in the keys of the tail-fit files.
TAIL_FORMS = ("exponential", "stretched", "gaussian", "deltafit2")

# Scenario A rates drawn above the computed ones, from the fast arm alone
# (data/fast_highrate/A/b<rate>), with the compressed form fitted jointly over 6 to 12 by
# pipeline/highrate.py. The fit also uses beta/H_* = 12, which lies above both panels.
HIGH_RATES = (9, 10, 11)

# Colours of scenarios A and B in the long paper, also used by the letter.
COLOR_A = "#0072B2"
COLOR_B = "#D55E00"
COLOR_B_TEXT = "#8f3d00"           # darker orange, for text on the scenario B region
COLOR_LTV = "0.30"
COLOR_GV = "k"
COLOR_FGJ = "0.15"


def load_inputs():
    """Tail fits of both scenarios, keyed "A" and "B", and the tail-averaged xi."""
    fits = {s: load_json("reduced", f"tail_fits_{s}.json") for s in ("A", "B")}
    return fits, load_json("reduced", "xi_tail.json")


def computed_rates(fits):
    """The rates of one scenario with a precise sample, in increasing order."""
    return sorted(int(b) for b in fits["precise"])


def norm(xi, scenario, rate):
    """f_PBH / (beta_PBH T_reh/GeV) for one scenario and rate."""
    return NORM0 * xi[scenario][str(rate)]["top1"]


def treh_bound(fits, xi, scenario, side, rates, form=FORM):
    """T_reh [GeV] at which f_PBH = 1, at each rate, for the precise or fast estimate.
    beta_PBH is the tail form `form` fitted jointly over the rates, Eq. (eq:joint_fit)."""
    return np.array([1.0 / (norm(xi, scenario, b) * fits[side][str(b)]["beta_weighted"][form])
                     for b in rates])


def log_treh_line(rates, treh):
    """log10 T_reh as a function of the rate. PCHIP through the computed rates, and the
    two end segments continued straight beyond them."""
    y = np.asarray(rates, float)
    lt = np.log10(treh)
    inner = PchipInterpolator(y, lt)

    def line(yy):
        yy = np.asarray(yy, float)
        out = np.empty_like(yy)
        m = (yy >= y[0]) & (yy <= y[-1])
        out[m] = inner(yy[m])
        lo, hi = yy < y[0], yy > y[-1]
        out[lo] = lt[0] + (yy[lo] - y[0]) * (lt[1] - lt[0]) / (y[1] - y[0])
        out[hi] = lt[-1] + (yy[hi] - y[-1]) * (lt[-1] - lt[-2]) / (y[-1] - y[-2])
        return out
    return line


def peak_mass(treh):
    """Peak mass M_* [M_sun] at the reheating temperature treh [GeV], Eq. (eq:MH_of_L)."""
    return M_COEF / np.maximum(treh, 1e-300) ** 2


def treh_of_peak_mass(mass):
    """Inverse of peak_mass."""
    return np.sqrt(M_COEF / np.maximum(mass, 1e-300))


# Gouttenoire and Volansky, arXiv:2305.04942, Eqs. (15) and (16), with delta_c = 0.50.
GV_A, GV_B, GV_C, GV_DC = 1.024, 0.6921, 0.8831, 0.50


def gv_beta(log10_T, beta_max):
    """beta/H_* at which f_PBH = 1 in Gouttenoire and Volansky. Their collapse probability
    P = exp[-A x^B (1 + delta_c)^(C x)], x = beta/H_*, is set to P = 2e-6 (0.14 GeV/T_reh),
    the value that gives f_PBH = 1. The root is searched in [2, beta_max], and a ValueError
    means there is none."""
    rhs = -np.log(2e-6 * (0.14 / 10 ** log10_T))
    return brentq(lambda x: GV_A * x ** GV_B * (1 + GV_DC) ** (GV_C * x) - rhs, 2.0, beta_max)


def gv_curve(log10_T, beta_max, y_lo, y_hi):
    """gv_beta on an array of log10 T_reh, NaN where there is no root or where the root
    lies outside [y_lo, y_hi], so that the line is not drawn there."""
    y = np.full_like(log10_T, np.nan)
    for i, v in enumerate(log10_T):
        try:
            y[i] = gv_beta(v, beta_max)
        except ValueError:
            pass
    y[(y < y_lo) | (y > y_hi)] = np.nan
    return y


def ltv_digitised():
    """The f_PBH = 1 bound of Lewicki, Toczek and Vaskonen (arXiv:2402.04158, Fig. 2),
    digitised every 0.1 in log10 T_reh (data/external/ltv2402_bound_digitised.json).

    The last points that fall below their neighbour are an artefact at the end of the
    extracted vector path and are dropped (one point, at log10 T = 8.6). The digitisation
    steps of about 0.01 in beta are smoothed with a quadratic Savitzky-Golay filter over 7
    points (0.7 decades). Returns log10 T, the smoothed beta/H_*, and the smoothed slope
    d(beta/H_*)/d(log10 T) at the first and last point."""
    ltv = load_json("external", "ltv2402_bound_digitised.json")
    x, y = np.array(ltv["logT"], float), np.array(ltv["beta"], float)
    while len(y) > 3 and y[-1] < y[-2]:
        x, y = x[:-1], y[:-1]
    dx = x[1] - x[0]
    smooth = savgol_filter(y, 7, 2, mode="interp")
    slope = savgol_filter(y, 7, 2, deriv=1, delta=dx, mode="interp")
    return x, smooth, slope[0], slope[-1]


def ltv_curve(lo, hi, n=801):
    """The LTV bound on n points of log10 T_reh from lo to hi. Beyond its published range,
    log10 T = -2 to 8.5, it is continued straight with the slope at each end."""
    xL, yL, s0, s1 = ltv_digitised()
    x = np.linspace(lo, hi, n)
    y = np.interp(x, xL, yL)
    y = np.where(x < xL[0], yL[0] + s0 * (x - xL[0]), y)
    y = np.where(x > xL[-1], yL[-1] + s1 * (x - xL[-1]), y)
    return x, y
