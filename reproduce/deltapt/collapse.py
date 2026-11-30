"""Critical-collapse weight of the PBH abundance, Eq. (eq:beta_pbh) of the long paper,

    beta_PBH = K Int_{delta_c}^inf (delta - delta_c)^gamma P(delta) d delta,
    gamma = 0.36,  K = 3.

Integrating by parts (the boundary terms vanish) gives a form that needs only the
survival function S(delta) = P(> delta),

    beta_PBH = K gamma Int_0^inf u^{gamma-1} S(delta_c + u) du .

Every tail used in the papers is a fitted survival, so this is the form evaluated here.
For S = A exp(-lambda x) it reduces to the closed forms below.

Two variables are in use. In the ratio x = delta/delta_c the threshold is x_c = 1 and a
shift in x is a shift delta_c x in delta, so scale = delta_c. In delta itself x_c =
delta_c and scale = 1.

The integrand is evaluated as log S, with S(x_c) factored out, because at the higher
rates S(x_c) falls far below double precision.
"""
from math import exp, log, log10
from math import gamma as gamma_function

import numpy as np
from scipy.integrate import quad

GAMMA_CC = 0.36                                  # critical-collapse exponent
K_CC = 3.0                                       # critical-collapse prefactor
GFUNC = float(gamma_function(1.0 + GAMMA_CC))    # Gamma(1 + gamma)


def beta_exp_closed_ratio(lam, A, dc):
    """beta_PBH for P(>x) = A exp(-lambda x) in the ratio x = delta/delta_c,
    K delta_c^gamma A Gamma(1+gamma) lambda^-gamma exp(-lambda)."""
    if lam is None or lam <= 0 or A <= 0:
        return 0.0
    return float(K_CC * dc ** GAMMA_CC * A * GFUNC * lam ** (-GAMMA_CC) * np.exp(-lam))


def beta_exp_closed_delta(lam, A, dc):
    """beta_PBH for P(>delta) = A exp(-lambda delta),
    K A Gamma(1+gamma) lambda^-gamma exp(-lambda delta_c)."""
    if lam is None or lam <= 0 or A <= 0:
        return 0.0
    return float(K_CC * A * GFUNC * lam ** (-GAMMA_CC) * np.exp(-lam * dc))


def logsurv_exponential(p1):
    """log S = polyval(p1, x), with p1 from np.polyfit(x, log S, 1)."""
    return lambda x: np.polyval(p1, np.asarray(x, float))


def logsurv_gaussian(p2):
    """log S = polyval(p2, x^2), with p2 from np.polyfit(x^2, log S, 1)."""
    return lambda x: np.polyval(p2, np.asarray(x, float) ** 2)


def logsurv_stretched(c, x0, lnA=0.0):
    """log S = log A - (x/x0)^c."""
    return lambda x: lnA - ((np.asarray(x, float) / x0) ** c)


def logsurv_from_surv(surv, floor=1e-300):
    """log S for a survival known only in linear space (for example DeltaFit2)."""
    def f(x):
        v = np.atleast_1d(np.asarray(surv(np.atleast_1d(np.asarray(x, float))), float))
        return np.log(np.maximum(v, floor))
    return f


def compaction_h(u, dc, f_max, gamma=GAMMA_CC):
    """Factor by which the compaction weight (C - C_c)^gamma modifies the integrand.

    At the collapse scale C = delta - delta^2/(4 f). With delta = delta_c (1 + u),
    C - C_c = delta_c u g(u), g(u) = 1 - delta_c (2 + u)/(4 f), so the by-parts integrand
    picks up h(u) = g^(gamma-1) [g + u g'], g' = -delta_c/(4 f). h vanishes at delta = 2f,
    where C reaches its maximum f, and is held at zero beyond.
    """
    g = 1.0 - dc * (2.0 + u) / (4.0 * f_max)
    val = g - u * dc / (4.0 * f_max)
    if g <= 0.0 or val <= 0.0:
        return 0.0
    return float(g ** (gamma - 1.0) * val)


def log10_beta_from_logsurv(logsurv, x_c=1.0, scale=1.0, gamma=GAMMA_CC, K=K_CC,
                            t_lo=-50.0, dead=60.0, f_max=None):
    """log10 beta_PBH for an arbitrary survival, given its logarithm.

    With u = exp(t),
        beta = K scale^gamma gamma Int exp(gamma t) S(x_c + e^t) dt .
    Below t_lo the survival equals S(x_c), so that part of the integral is added in
    closed form, exp(gamma t_lo)/gamma. The upper limit is moved out until the integrand
    has fallen by `dead` e-folds. f_max switches on the compaction weight compaction_h.
    Returns -inf when the survival vanishes above the threshold.
    """
    l0 = float(np.atleast_1d(logsurv(x_c))[0])
    if not np.isfinite(l0):
        return -np.inf
    t_cap = None
    if f_max is not None:
        u_cap = 2.0 * f_max / scale - 1.0        # delta = 2 f, where C is maximal
        if u_cap <= 0.0:
            return -np.inf
        t_cap = log(u_cap)

    def d(t):
        return float(np.atleast_1d(logsurv(x_c + np.exp(t)))[0]) - l0

    t_hi = t_lo + 2.0
    for _ in range(400):
        if t_cap is not None and t_hi >= t_cap:
            t_hi = t_cap
            break
        if gamma * (t_hi - t_lo) + d(t_hi) < -dead:
            break
        t_hi += 0.5

    def integrand(t):
        val = gamma * t + d(t)
        y = exp(val) if val > -700.0 else 0.0
        if y and f_max is not None:
            y *= compaction_h(exp(t), scale, f_max, gamma)
        return y

    integral, _ = quad(integrand, t_lo, t_hi, limit=400)
    head = exp(gamma * t_lo) / gamma
    if f_max is not None:
        head *= (1.0 - scale / (2.0 * f_max)) ** gamma
    integral += head
    if not (integral > 0.0) or not np.isfinite(integral):
        return -np.inf
    return (log10(K) + gamma * log10(scale) + log10(gamma)
            + l0 / np.log(10.0) + log10(integral))


def beta_from_logsurv(logsurv, x_c=1.0, scale=1.0, gamma=GAMMA_CC, K=K_CC, f_max=None):
    """beta_PBH in linear space, 0 where it underflows."""
    lg = log10_beta_from_logsurv(logsurv, x_c=x_c, scale=scale, gamma=gamma, K=K,
                                 f_max=f_max)
    if not np.isfinite(lg) or lg < -300.0:
        return 0.0
    return float(10.0 ** lg)
