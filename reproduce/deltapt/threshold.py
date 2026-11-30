"""Collapse threshold from the shape of each compaction profile.

Escriva, Germani and Sheth (arXiv:1907.13311) define the shape parameter (their Eq. 3)

    q = - C''(r_m) r_m^2 / (4 C(r_m)) ,

the normalised curvature of the non-linear compaction at its maximum, and the threshold
for radiation (their Eq. 8)

    C_c(q) = (4/15) e^{-1/q} q^{1 - 5/(2q)} / gamma_lower(5/(2q), 1/q) ,

which runs from 2/5 as q -> 0 to f = 2/3 as q -> infinity. C_c applies to the non-linear
compaction C_nl = C_lin - C_lin^2/(4f), Eq. (eq:compaction_nl) of the long paper. Its
linear counterpart, Eq. (eq:dc_linear), is delta_c = 2f [1 - sqrt(1 - C_c/f)]. Both
scenarios use this radiation-fluid threshold.
"""
import numpy as np
from scipy import special

F_W = 2.0 / 3.0            # f for radiation
Q_MIN, Q_MAX = 1e-3, 1e4


def delta_c_of_q(q):
    """Threshold C_c(q) of EGS Eq. 8, vectorised.

    The lower incomplete gamma is computed in logs, so that 5/(2q) up to about 2500
    does not overflow. Below Q_MIN and above Q_MAX the analytic limits 2/5 and 2/3 are
    used, because the incomplete gamma underflows there.
    """
    q = np.atleast_1d(np.asarray(q, float))
    out = np.full(q.shape, np.nan)
    ok = np.isfinite(q) & (q > 0)
    a = 5.0 / (2.0 * q[ok])
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        log_lower = special.gammaln(a) + np.log(np.maximum(
            special.gammainc(a, 1.0 / q[ok]), 1e-300))
        log_num = np.log(4.0 / 15.0) - 1.0 / q[ok] + (1.0 - 5.0 / (2.0 * q[ok])) * np.log(q[ok])
        out[ok] = np.exp(log_num - log_lower)
    out = np.where(np.isfinite(out), out, np.nan)
    out[q <= Q_MIN] = 0.4
    out[q >= Q_MAX] = F_W
    return out if out.size > 1 else float(out[0])


def lin_from_nl(c_nl, f=F_W):
    """Invert C_nl = C_lin - C_lin^2/(4f) on the branch where C_lin -> C_nl as C_nl -> 0."""
    c_nl = np.asarray(c_nl, float)
    r = 1.0 - c_nl / f
    return np.where(r >= 0.0, 2.0 * f * (1.0 - np.sqrt(np.clip(r, 0, None))), np.nan)


def q_from_profile(r, C, r_m, half_width=0.35):
    """Shape parameter q (EGS Eq. 3) of a measured profile C(r) peaked at r_m.

    C''(r_m) comes from a quadratic least-squares fit over |ln(r/r_m)| < half_width, not
    from a finite difference, because each profile is a single noisy realisation.
    """
    r = np.asarray(r, float)
    C = np.asarray(C, float)
    m = np.isfinite(r) & np.isfinite(C) & (r > 0)
    r, C = r[m], C[m]
    if r.size < 7 or not np.isfinite(r_m) or r_m <= 0:
        return np.nan
    w = np.abs(np.log(r / r_m)) < half_width
    if w.sum() < 7:
        return np.nan
    try:
        c2, _, _ = np.polyfit(r[w] - r_m, C[w], 2)
    except Exception:
        return np.nan
    Cpp = 2.0 * c2
    Cm = np.interp(r_m, r, C)
    if not np.isfinite(Cpp) or not np.isfinite(Cm) or Cm <= 0:
        return np.nan
    return -Cpp * r_m ** 2 / (4.0 * Cm)
