"""Conformal-time top axis for figures plotted against cosmic time t H_*.

    eta(t) H_* = int_0^t dt' H_* / a(t') ,    a(0) = 1 ,

so a = 1 and eta = 0 at t = 0, the time at which one bubble nucleates per Hubble volume
and Hubble time. The scale factor of the solver starts at e^{t_min}, so it is rescaled to
a(0) = 1 and eta is shifted to eta(0) = 0. The map t -> eta increases strictly and is
inverted by linear interpolation. Outside the tabulated range it is continued with the
end slopes d eta/dt = 1/a, which matplotlib needs when it probes the axis limits.
"""
import numpy as np
from matplotlib.ticker import NullFormatter


def conformal_time(t, a, t0=0.0):
    """eta H_* on the grid t, with a(t0) = 1 and eta(t0) = 0 (trapezoid rule)."""
    t = np.asarray(t, float)
    a = np.asarray(a, float) / np.interp(t0, t, a)
    eta = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / a[1:] + 1.0 / a[:-1]) * np.diff(t))])
    return eta - np.interp(t0, t, eta), a


def _maps(t, eta, a):
    t, eta = np.asarray(t, float), np.asarray(eta, float)
    if np.any(np.diff(t) <= 0) or np.any(np.diff(eta) <= 0):
        raise ValueError("t and eta must both increase strictly")
    s0, s1 = 1.0 / a[0], 1.0 / a[-1]

    def fwd(x):
        x = np.asarray(x, float)
        y = np.interp(x, t, eta)
        y = np.where(x < t[0], eta[0] + (x - t[0]) * s0, y)
        return np.where(x > t[-1], eta[-1] + (x - t[-1]) * s1, y)

    def inv(y):
        y = np.asarray(y, float)
        x = np.interp(y, eta, t)
        x = np.where(y < eta[0], t[0] + (y - eta[0]) / s0, x)
        return np.where(y > eta[-1], t[-1] + (y - eta[-1]) / s1, x)

    return fwd, inv


def conformal_maps(t, a):
    """The pair of functions (t -> eta, eta -> t) for the background (t, a)."""
    eta, a1 = conformal_time(t, a)
    return _maps(t, eta, a1)


def eta_at(t, a, tq):
    """eta H_* at the cosmic times tq."""
    return conformal_maps(t, a)[0](tq)


def _secondary_axis(ax, functions, major, minor, fmt, label, labelpad):
    ax.tick_params(axis="x", which="both", top=False, labeltop=False)
    sec = ax.secondary_xaxis("top", functions=functions)
    sec.set_xticks(list(major))
    sec.set_xticks(list(minor), minor=True)
    if fmt is None:
        fmt = lambda v: r"$%g$" % v
    sec.set_xticklabels([fmt(v) for v in major])
    sec.xaxis.set_minor_formatter(NullFormatter())       # a log parent would label minors
    sec.tick_params(axis="x", which="both", direction="in")
    sec.set_xlabel(label, labelpad=labelpad)
    return sec


def add_conformal_axis(ax, t, a, major, minor=(), fmt=None, label=r"$\eta\,H_\star$",
                       labelpad=6.0):
    """Top axis in conformal time for a panel whose x data are t H_*. The ticks of the
    top spine are switched off, so only one set of ticks sits on it."""
    return _secondary_axis(ax, conformal_maps(t, a), major, minor, fmt, label, labelpad)


def add_cosmic_axis(ax, t, a, major, minor=(), fmt=None, label=r"$t\,H_\star$",
                    labelpad=6.0):
    """Top axis in cosmic time for a panel whose x data are eta H_*."""
    t_to_eta, eta_to_t = conformal_maps(t, a)
    return _secondary_axis(ax, (eta_to_t, t_to_eta), major, minor, fmt, label, labelpad)
