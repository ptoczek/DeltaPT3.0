"""Bands in the collapse scale L_max, and the smoothed density of the collapse ratio in each.

Two figures split the histories of one rate into quantile bands of L_max, Eq. (eq:Lmax_def),
and draw the density of x = delta/delta_c, Eq. (eq:ratio_def), band by band. The density
is a Gaussian kernel estimate. Its 1 sigma band comes from a bootstrap that resamples the
histories and also varies the bandwidth.
"""
import numpy as np


def quantile_bands(L_max, nband, min_count):
    """Quantile bands of L_max. Returns the nband + 1 edges and a list of (index, mask).

    A history belongs to band i when edges[i] < L_max <= edges[i + 1]. L_max takes the
    discrete values of the solver's grid of radii, so two edges can coincide and leave a
    band nearly empty. Bands with fewer than min_count histories are left out.
    """
    edges = np.quantile(L_max, np.linspace(0, 1, nband + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    bands = []
    for i in range(nband):
        mask = (L_max > edges[i]) & (L_max <= edges[i + 1])
        if mask.sum() >= min_count:
            bands.append((i, mask))
    return edges, bands


def _bandwidth(v):
    """Silverman's rule on the robust spread, min(std, IQR/1.349)."""
    iqr = np.subtract(*np.percentile(v, [75, 25]))
    sig = min(v.std(ddof=1), iqr / 1.349) if iqr > 0 else v.std(ddof=1)
    return 0.9 * sig * v.size ** (-0.2)


def _kde(v, x, h):
    z = (x[:, None] - v[None, :]) / h
    return np.exp(-0.5 * z * z).sum(axis=1) / (v.size * h * np.sqrt(2.0 * np.pi))


def _unit_area(y, x):
    """Rescale y to unit area on the plotted interval.

    Part of the kernel sum spills below x = 0, where no history sits, and that part grows
    as a band moves towards x = 0. Without this rescaling the bands would carry different
    areas and their shapes could not be compared.
    """
    area = np.trapezoid(y, x)
    return y / area if area > 0 else y


def smooth_pdf_ci(v, lo, hi, floor, npts=400, nboot=300, seed=12345, hjit=1.4):
    """Kernel density of v on [lo, hi] with its 16th to 84th percentile bootstrap band.

    Each replicate resamples v with replacement and draws its bandwidth log-uniformly in
    [h/hjit, h*hjit], since Silverman's rule is a choice and the tail is sensitive to it.
    Far in the tail many replicates hold no history, so their lower percentile is zero.
    The lower edge is clamped at floor, the bottom of the axis, and the upper edge is
    dropped where it falls below floor.

    Returns (x, y, y_lo, y_hi).
    """
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    h = _bandwidth(v)
    x = np.linspace(lo, hi, npts)
    y = _unit_area(_kde(v, x, h), x)

    rng = np.random.default_rng(seed)
    n = v.size
    log_jit = np.log(hjit)
    reps = np.empty((nboot, npts), float)
    for b in range(nboot):
        hb = h * np.exp(rng.uniform(-log_jit, log_jit))
        reps[b] = _unit_area(_kde(v[rng.integers(0, n, n)], x, hb), x)
    y_lo = np.percentile(reps, 16.0, axis=0)
    y_hi = np.percentile(reps, 84.0, axis=0)
    y_lo = np.where(y_lo > floor, y_lo, floor)
    y_hi = np.where(y_hi > floor, y_hi, np.nan)
    return x, y, y_lo, y_hi
