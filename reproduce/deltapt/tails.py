"""DeltaFit2, the five-parameter tail form of Eq. (eq:DF2_density), as a survival function.

The density f(d) = A exp[(e/2)(d - mu) - lam |1 - exp((e/2)(d - mu))|^b] becomes, with
u = exp[(e/2)(d - mu)], f dd = (2A/e) exp[-lam |1 - u|^b] du, so the survival is

    u > 1 :  S = N Gamma(1/b) Q(1/b, lam (u - 1)^b)
    u < 1 :  S = N Gamma(1/b) [2 - Q(1/b, lam (1 - u)^b)]

with Q the regularised upper incomplete gamma function and N one free normalisation. The
far tail falls as a double exponential, exp[-lam e^{(e b/2)(d - mu)}].
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import gamma as gamma_function
from scipy.special import gammaincc


def surv(x, lnN, e, mu, lnlam, b):
    """DeltaFit2 survival S(x) for the parameters (ln N, e, mu, ln lam, b)."""
    lam = np.exp(lnlam)
    u = np.exp(0.5 * e * (np.asarray(x, float) - mu))
    z = lam * np.abs(1.0 - u) ** b
    Q = gammaincc(1.0 / b, z)
    return np.exp(lnN) * gamma_function(1.0 / b) * np.where(u > 1.0, Q, 2.0 - Q)


def fit(x, npts=2500, n_ref=None, kmin=1, p0=None):
    """Fit DeltaFit2 to the empirical survival of the sorted sample x (largest first).

    The whole curve is fitted, sampled evenly in log S so the tail is not swamped by the
    bulk. n_ref is the number of histories attempted, the denominator of the survival,
    when x holds only the kept ones. kmin > 1 leaves out the kmin - 1 most extreme
    histories. p0 replaces the nine starting points by one (used for bootstrap replicas).
    """
    n = int(n_ref) if n_ref else x.size
    S_data = np.arange(1, x.size + 1) / n
    kmin = max(1, min(int(kmin), x.size))
    idx = np.unique(np.round(np.geomspace(kmin, x.size, npts)).astype(int)) - 1
    xs, Ss = x[idx], S_data[idx]

    def residual(p):
        with np.errstate(all="ignore"):
            return np.log(np.maximum(surv(xs, *p), 1e-300)) - np.log(Ss)

    starts = [list(p0)] if p0 is not None else \
        [[0.0, e0, float(np.median(x)), 0.0, b0] for e0 in (5.0, 20.0, 60.0)
         for b0 in (0.6, 1.0, 1.5)]
    best = None
    for start in starts:
        try:
            r = least_squares(residual, start,
                              bounds=([-60, 0.05, -5, -25, 0.15], [60, 2000, 5, 25, 8]),
                              max_nfev=4000)
            if best is None or r.cost < best.cost:
                best = r
        except Exception:
            pass
    if best is None:
        return None
    rms = float(np.sqrt(np.mean(residual(best.x) ** 2)))
    return dict(p=best.x, lnN=best.x[0], eps=best.x[1], mu=best.x[2],
                lam=float(np.exp(best.x[3])), beta=best.x[4], rms=rms,
                S1=float(surv(np.array([1.0]), *best.x)[0]))
