"""Fit of the curvature spectrum to the measured variance (Fig. fig:PR_fitfunc of the long paper).

(a) The variance sigma_R^2(L) measured at six rates (circles, every second bin), and the
variance implied by the fitted spectrum through the top-hat window, Eq. (eq:sigmafromP):
the fit at each rate (solid) and the joint fit of Eq. (eq:PR_coeffs) (dashed).
(b) The spectra themselves, Eq. (eq:PR_fit), faded above the peak, where the variance does
not constrain the decay.

The fit at each rate frees only the peak height and position. The width c and the slope
n_UV = 3 are held at their joint values, since the variance does not constrain them and
freeing them lets the fit jump between a sharp and a broad peak. At beta/H_* = 15 and 20
the bins below k = calH_max hold imposed, not evolved, values. They are not drawn and
carry no weight in the fits.

Inputs: data/spectrum/pk_spectrum_sigma_fine_hiN_b*.csv, data/reduced/PR_fit_LV16_a3.json
(made by pipeline/spectrum_fit.py). Run: python figures/long/PR_fitfunc_validation.py [--out DIR]
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy.optimize import least_squares

from deltapt.colors import rate_colors
from deltapt.files import load_json, save_figure
from deltapt.spectrum import P_R, fit_data, joint_params, read_spectrum
from deltapt.style import apply_paper_style

BETAS = [4, 6, 8, 11, 15, 20]  # rates beta/H_* shown
UV_ALPHA = 0.28                # opacity of the spectra above their peak
LW_FIT, LW_JOINT = 1.7, 1.2
FIGSIZE = (7.4, 3.85)
TAG_FS, TAG_PAD = 11.0, 0.022


def fit_peak(d, c):
    """Fit at one rate with the peak height and position free and the width held at c.
    Started from four peak positions, with the amplitude set by a linear least squares."""
    kf, s2, M, w = d["kf"], d["s2"], d["M"], d["w"]

    def res(p):
        return w * (M @ P_R(kf, np.exp(p[0]), np.exp(p[1]), c) - s2)

    best, chi2_best = None, np.inf
    for lk in np.log([1.0, 2.0, 4.0, 8.0]):
        Ms = M @ P_R(kf, 1.0, np.exp(lk), c)
        la = np.log(np.sum(w * w * Ms * s2) / np.sum((w * Ms) ** 2))
        r = least_squares(res, [la, lk], method="trf", max_nfev=5000)
        if np.sum(r.fun ** 2) < chi2_best:
            chi2_best, best = float(np.sum(r.fun ** 2)), r.x
    return np.exp(best[0]), np.exp(best[1]), c


def panel_tag(ax, text):
    return ax.text(TAG_PAD, 1 - TAG_PAD, text, transform=ax.transAxes, ha="left", va="top",
                   fontsize=TAG_FS, zorder=9,
                   bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="0.75", lw=0.7,
                             alpha=0.93))


def faded_loglog(ax, k, P, colour, ls, lw):
    """P(k), opaque up to its peak and faded above it."""
    ip = int(np.argmax(P))
    ax.loglog(k[:ip + 1], P[:ip + 1], ls=ls, color=colour, lw=lw, alpha=0.95,
              solid_joinstyle="round", zorder=3)
    ax.loglog(k[ip:], P[ip:], ls=ls, color=colour, lw=lw, alpha=UV_ALPHA, zorder=2)


def even_decades(v, _pos):
    e = int(round(np.log10(v)))
    return rf"$10^{{{e}}}$" if e % 2 == 0 else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    g = load_json("reduced", "PR_fit_LV16_a3.json")["global_"]
    coeffs = [g[key] for key in ("A0", "A1", "k0", "k1", "c0", "c1")]

    apply_paper_style()
    plt.rcParams["xtick.minor.visible"] = True
    plt.rcParams["ytick.minor.visible"] = True
    plt.rcParams["lines.solid_capstyle"] = "round"

    fig, (axS, axP) = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw=dict(wspace=0.28))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.205, top=0.978)
    for col, b in zip(rate_colors(len(BETAS)), BETAS):
        d = fit_data(b)
        P_joint, k_joint, c_joint = joint_params(float(b), *coeffs)
        Pp = P_R(d["kf"], *fit_peak(d, c_joint))
        Pg = P_R(d["kf"], P_joint, k_joint, c_joint)
        table = read_spectrum(b)
        kc, s2c = table["k_over_kmax"], table["sigR"] ** 2
        keep = (kc >= max(1e-3, d["k_evolved"] * (1 - 1e-9))) & (kc <= 100.0)
        axS.loglog(kc[keep][::2], s2c[keep][::2], ls="none", marker="o", ms=2.4, mfc="none",
                   mec=col, mew=0.7, zorder=4)
        axS.loglog(d["kf"], d["M"] @ Pp, "-", color=col, lw=LW_FIT, zorder=3, label=rf"${b}$")
        axS.loglog(d["kf"], d["M"] @ Pg, "--", color=col, lw=LW_JOINT, zorder=3)
        faded_loglog(axP, d["kf"], Pp, col, "-", LW_FIT)
        faded_loglog(axP, d["kf"], Pg, col, "--", LW_JOINT)

    for ax in (axS, axP):
        ax.grid(which="major", axis="both", color="0.75", lw=0.5, alpha=0.5, zorder=0)
        ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=20))
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1,
                                              numticks=100))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=20))
        ax.yaxis.set_major_formatter(FuncFormatter(even_decades))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1,
                                              numticks=100))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(1e-3, 1e2)
    axS.set_ylim(1e-9, 1.0)
    axP.set_ylim(1e-9, 0.3)
    axS.set_xlabel(r"$1/(L\,\mathcal{H}_{\max})$", labelpad=2)
    axS.set_ylabel(r"$\sigma_\mathcal{R}^2(L)$", labelpad=3)
    axP.set_xlabel(r"$k/\mathcal{H}_{\max}$", labelpad=2)
    axP.set_ylabel(r"$\mathcal{P}_\mathcal{R}(k)$", labelpad=3)
    panel_tag(axS, "(a)")
    panel_tag(axP, "(b)")

    leg = axS.legend(loc="lower right", bbox_to_anchor=(0.985, 0.02), ncol=2,
                     columnspacing=0.9, handlelength=1.5, handletextpad=0.45,
                     title=r"$\beta/H_\star$")
    leg.get_frame().set_linewidth(0.7)
    leg.set_zorder(8)
    leg.get_title().set_fontsize(plt.rcParams["legend.fontsize"])
    style = [Line2D([0], [0], ls="none", marker="o", ms=3.0, mfc="none", mec="0.25", mew=0.8,
                    label="simulation"),
             Line2D([0], [0], color="0.25", lw=LW_FIT, label="fit at each rate"),
             Line2D([0], [0], color="0.25", lw=LW_JOINT, ls="--", label="joint parametrisation"),
             Line2D([0], [0], color="0.25", lw=LW_FIT, alpha=UV_ALPHA,
                    label="unmeasured UV tail")]
    fig.legend(handles=style, loc="lower center", bbox_to_anchor=(0.535, 0.0), ncol=4,
               frameon=False, handlelength=2.0, handletextpad=0.5, columnspacing=1.6,
               borderpad=0.25)

    save_figure(fig, "PR_fitfunc_validation.pdf", args.out)


if __name__ == "__main__":
    main()
