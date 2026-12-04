"""Curvature spectrum fitted to the measured variance on balls, Sec. sec:PR_spectrum.

The solver gives sigma_R(L), the spread of the curvature perturbation averaged over balls
of radius L, on a grid of radii at each rate beta/H_*. The variance is related to the
spectrum through the top-hat window, Eq. (eq:sigmafromP). This module

* cleans the measured variance and resamples it on a fine grid of k = 1/L,
* builds the window operator M, with sigma_R^2(1/k_i) = sum_j M_ij P_R(k_j),
* builds the weights of the misfit, Eq. (eq:PR_weights),
* holds the fitted form, Eq. (eq:PR_fit), and its joint parametrisation in beta/H_*,
  Eq. (eq:PR_coeffs).

Wavenumbers are in units of calH_max, so k = 1/(L calH_max). The data files are
data/spectrum/pk_spectrum_sigma_fine_hiN_b<beta>.csv, with columns k_over_kmax, k_phys,
count, sigR, sigDC, sigDN, sigPhi, sigPsi.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import medfilt

from deltapt.files import data_path

NF = 120                  # points of the fine, uniform grid in ln k
K_MONO_MAX = 15.0         # the variance is made non-decreasing below this k
MEDIAN_WIN = 3            # median filter on ln sigma^2, removes single-bin spikes
DIP_KLO, DIP_KHI = 0.3, 1.6   # k range where a decreasing variance is flagged as a dip
DIP_WEIGHT = 0.05         # weight of a flagged bin
K_UV_TRUST = 15.0         # above this k the weight falls to UV_WEIGHT, Eq. (eq:PR_weights):
UV_WEIGHT = 0.0           # the variance has saturated there and carries no information on P_R
SCA_FLOOR = 1e-3          # the misfit is relative to max(sigma^2, SCA_FLOOR max sigma^2)
N_UV = 3.0                # ultraviolet slope of Eq. (eq:PR_fit), fixed (Elor:2023xbz)
C_LO, C_HI = 0.05, 60.0   # bounds of the width c


def read_spectrum(beta):
    """The measured table at one rate, as a structured array with named columns."""
    path = data_path("spectrum", f"pk_spectrum_sigma_fine_hiN_b{beta}.csv")
    return np.genfromtxt(path, delimiter=",", names=True)


def window2(x):
    """Square of the top-hat window W(x) = 3 (sin x - x cos x) / x^3, Eq. (eq:sigmafromP)."""
    x = np.asarray(x, float)
    o = np.ones_like(x)
    m = x > 1e-4
    xm = x[m]
    o[m] = (3 * (np.sin(xm) - xm * np.cos(xm)) / xm ** 3) ** 2
    return o


def make_monotone(k, s2):
    """The variance on balls can only grow as the radius shrinks, since a smaller ball
    admits more modes. Keep the bins that set a new running maximum (below K_MONO_MAX)
    and interpolate ln sigma^2 linearly in ln k between them."""
    y = np.log(np.maximum(s2, 1e-300))
    x = np.log(k)
    idx = np.where(k <= K_MONO_MAX)[0]
    anchors = [idx[0]]
    run = y[idx[0]]
    for i in idx[1:]:
        if y[i] >= run - 1e-9:
            anchors.append(i)
            run = y[i]
    anchors = np.array(anchors)
    y_new = y.copy()
    y_new[idx] = np.interp(x[idx], x[anchors], y[anchors])
    return np.exp(y_new)


def dip_mask(k, s2):
    """Bins with DIP_KLO <= k <= DIP_KHI whose variance sits below the running maximum.
    The fast transitions show such a dip just below k = 1. A cumulative variance cannot
    decrease, so these bins are numerical and get a low weight."""
    mask = np.zeros(len(k), bool)
    run = -np.inf
    for i in range(len(k)):
        if s2[i] >= run:
            run = s2[i]
        elif DIP_KLO <= k[i] <= DIP_KHI:
            mask[i] = True
    return mask


def imposed_kmax(table):
    """Largest k of the bins whose super-horizon values were set from Phi = Psi and
    R = 3 Psi / 2 rather than evolved (the runs at beta/H_* = 15, 17, 20). Those bins
    carry Phi == Psi to all digits and R/Psi within 0.25 of 3/2. Returns 0 when fewer
    than four bins qualify."""
    imp = (np.isclose(table["sigPhi"], table["sigPsi"], rtol=1e-6)
           & (np.abs(table["sigR"] / table["sigPsi"] - 1.5) < 0.25))
    return float(table["k_over_kmax"][imp].max()) if imp.sum() > 3 else 0.0


def fit_data(beta):
    """Everything a fit at one rate needs, as a dict:
    kf the fine k grid, s2 the cleaned variance on it, M the window operator,
    w the weights of the misfit w (M P - s2), and k_evolved the first evolved bin
    (0 when no bin is imposed)."""
    table = read_spectrum(beta)
    kc = np.array(table["k_over_kmax"], float)
    s2_meas = np.array(table["sigR"], float) ** 2

    # Some runs lost their lowest bins. The grid starts at k = 1e-3 with ten bins per
    # decade, and the missing bins are extrapolated with a power law through the lowest
    # four, so that every rate is fitted on the same range.
    if kc[0] > 1e-3 * 1.05:
        lk = np.log(kc[:4])
        ls = np.log(np.maximum(s2_meas[:4], 1e-300))
        slope, icpt = np.polyfit(lk, ls, 1)
        n_first = int(round((np.log10(kc[0]) + 3.0) / 0.1))
        if n_first >= 1:
            k_pad = 10.0 ** (-3.0 + 0.1 * np.arange(n_first))
            s2_pad = np.exp(icpt + slope * np.log(k_pad))
            kc = np.concatenate([k_pad, kc])
            s2_meas = np.concatenate([s2_pad, s2_meas])

    dip = dip_mask(kc, s2_meas)                  # on the raw variance, before the filter
    s2_meas = np.exp(medfilt(np.log(np.maximum(s2_meas, 1e-300)), MEDIAN_WIN))
    s2_meas = make_monotone(kc, s2_meas)

    lnk_meas = np.log(kc)
    lnk = np.linspace(lnk_meas.min(), lnk_meas.max(), NF)
    kf = np.exp(lnk)
    dlnk = lnk[1] - lnk[0]
    s2 = np.clip(CubicSpline(lnk_meas, s2_meas)(lnk), 0, None)
    w_dip = np.clip(np.interp(lnk, lnk_meas, np.where(dip, DIP_WEIGHT, 1.0)), DIP_WEIGHT, 1.0)
    M = window2(np.outer(1.0 / kf, kf)) * dlnk
    sca = np.maximum(s2, SCA_FLOOR * s2.max())
    w_uv = UV_WEIGHT + (1.0 - UV_WEIGHT) / (1.0 + (kf / K_UV_TRUST) ** 6)
    w = (w_dip / sca) * w_uv

    # zero weight on the imposed bins and on the interpolated points between the last
    # imposed bin and the first evolved one
    k_evolved = 0.0
    kimp = imposed_kmax(table)
    if kimp > 0:
        k_all = table["k_over_kmax"]
        k_evolved = float(k_all[k_all > kimp].min())
        w = np.where(kf < k_evolved * (1 - 1e-9), 0.0, w)
    return dict(kf=kf, s2=s2, M=M, w=w, k_evolved=k_evolved)


def P_R(k, P_peak, k_p, c, n_uv=N_UV):
    """Eq. (eq:PR_fit): a k^3 rise, a peak of height P_peak at k_p with width c, and a
    k^(-n_uv) decay. It is Eq. 16 of Lewicki and Vaskonen (arXiv:2511.15687) with the
    infrared slope set to the causal value 3, written in logarithms to avoid overflow."""
    lx = np.log(np.asarray(k, float) / k_p)
    return P_peak * np.exp(c * np.log(3.0 + n_uv)
                           - c * np.logaddexp(np.log(n_uv) - (3.0 / c) * lx,
                                              np.log(3.0) + (n_uv / c) * lx))


def joint_params(beta, A0, A1, k0, k1, c0, c1):
    """Eq. (eq:PR_coeffs): P_peak, k_p and c at the rate beta/H_* from their power laws,
    with c kept inside [C_LO, C_HI]."""
    return A0 * beta ** A1, k0 * beta ** k1, float(np.clip(c0 * beta ** c1, C_LO, C_HI))
