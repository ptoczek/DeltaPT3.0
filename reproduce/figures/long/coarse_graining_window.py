"""False-vacuum fraction F_L of balls of six radii on one history, against Fbar (Fig. fig:cg_window of the long paper).

F_L(t) of Eq. (eq:Fk) on the beta/H_* = 5 catalogue history, for six radii of the
solver's 32-radius grid. The solid curves evaluate Eq. (eq:Fk) from the catalogue on a
fine time grid. The dashed curve is Fbar of Eq. (eq:F_bkg), from the solver's
background. Triangles mark the arrival of the first bubble in each ball.

Evaluating Eq. (eq:Fk) over the four million bubbles of the catalogue takes a few
minutes.

Inputs: data/catalogue/{profile_A,catalogue_A,bkg_A}_g1692999.dat.
Run: python figures/long/coarse_graining_window.py [--out DIR]
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator

from deltapt.background import RefBackground
from deltapt.catalogue import CSTAR, arrival_eta, load_catalogue, t_max
from deltapt.colors import rate_colors, scale_colors
from deltapt.conformal import add_conformal_axis
from deltapt.files import save_figure
from deltapt.kinetic import load_profile
from deltapt.style import apply_paper_style

RADII = (0, 6, 12, 18, 24, 31)     # indices on the 32-radius grid of the profile table
NT = 1700                          # points of the fine time grid
T_LO, T_HI = -1.45, 1.40           # window in t H_*


def overlap_volume(R, L, d):
    """V_j^(L) of Eq. (eq:Fk), the volume of a bubble of comoving radius R centred a
    distance d from the centre of D_L, intersected with D_L: the smaller sphere when one
    lies inside the other, the lens when they cross, zero when they are disjoint."""
    V = np.zeros_like(R)
    inside = d <= np.abs(L - R)
    V[inside] = (4.0 * np.pi / 3.0 * np.minimum(R, L) ** 3)[inside]
    lens = (~inside) & (d < L + R)
    num = (R + L - d) ** 2 * (d ** 2 + 2 * d * (R + L) - 3 * (R - L) ** 2) / (16.0 * d)
    V[lens] = (4.0 * np.pi / 3.0 * num)[lens]
    return V


def F_of_eta(etas, L, eta_nuc, d, chunk=16384):
    """F_L = prod_j (1 - V_j^(L)/V_L) at the conformal times etas, Eq. (eq:Fk), with
    R_j = eta - eta_nuc_j, Eq. (eq:Rapprox).

    Bubbles are taken in order of arrival at D_L, so the loop stops at the first chunk
    that has not reached the ball by the last time. F_L is exactly 0 wherever one bubble
    covers the whole ball.
    """
    etas = np.asarray(etas, float)
    logF = np.zeros(etas.size)
    swallowed = np.zeros(etas.size, bool)
    VL = 4.0 * np.pi / 3.0 * L ** 3

    arrival = arrival_eta(eta_nuc, d, L)
    o = np.argsort(arrival)
    arrival, en, dd = arrival[o], eta_nuc[o], d[o]

    for s in range(0, en.size, chunk):
        if arrival[s] >= etas[-1]:
            break
        e = min(s + chunk, en.size)
        R = np.maximum(etas[:, None] - en[None, s:e], 0.0)
        D = np.broadcast_to(dd[None, s:e], R.shape)
        x = np.clip(overlap_volume(R, L, D) / VL, 0.0, 1.0)
        swallowed |= (x >= 1.0).any(axis=1)
        logF += np.log1p(-np.minimum(x, 1.0 - 1e-14)).sum(axis=1)

    F = np.exp(logF)
    F[swallowed] = 0.0
    return F


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    Lg = load_profile("A", CSTAR)["Lg"]              # the solver's radius grid
    bg = RefBackground(tag="A", cstar=CSTAR)
    calH_max = float(bg.calH.max())
    tmax = t_max(bg)
    eta_nuc, d = load_catalogue()

    t = np.linspace(T_LO, T_HI, NT)
    etas = bg.eta_of_t(t)
    Fbar = bg.Fbar_of_t(t)
    FL = {i: F_of_eta(etas, float(Lg[i]), eta_nuc, d) for i in RADII}
    t_first = {i: float(bg.t_of_eta(arrival_eta(eta_nuc, d, float(Lg[i])).min()))
               for i in RADII}

    apply_paper_style()
    plt.rcParams["legend.fontsize"] = 9.0          # two legends on a short panel
    plt.rcParams["savefig.bbox"] = "standard"
    cols = scale_colors(len(RADII))
    c_bar = rate_colors(1)[0]

    fig, ax = plt.subplots(1, 1, figsize=(7.0, 4.0))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.129, top=0.866)

    for c, i in zip(cols, RADII):
        ax.plot(t, FL[i], "-", color=c, lw=1.7, zorder=4, solid_capstyle="round",
                label=r"$%.2f$" % (Lg[i] * calH_max))
        ax.plot([t_first[i]], [1.035], marker="v", color=c, ms=4.6, zorder=6, clip_on=False)
    ax.plot(t, Fbar, color=c_bar, lw=1.9, ls=(0, (5, 2)), zorder=7)
    ax.axvline(tmax, color="0.35", lw=1.0, ls=":", zorder=1)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-0.02, 1.09)
    ax.set_xlabel(r"$t\,H_\star$")
    ax.set_ylabel(r"$F_L$")
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))

    legend_L = ax.legend(loc="lower left", title=r"$L\,\mathcal{H}_{\max}$", ncol=2,
                         handlelength=1.5, labelspacing=0.22, columnspacing=1.0,
                         borderpad=0.38, bbox_to_anchor=(0.010, 0.012))
    legend_L.get_frame().set_linewidth(0.7)
    legend_L.get_title().set_fontsize(9.0)
    ax.add_artist(legend_L)
    handles = [Line2D([], [], color=c_bar, lw=1.9, ls=(0, (5, 2)), label=r"$\bar F$"),
               Line2D([], [], color="0.35", lw=1.0, ls=":", label=r"$t_{\max}$"),
               Line2D([], [], color="0.45", lw=0, marker="v", ms=4.6, label=r"$j=1$")]
    legend = ax.legend(handles=handles, loc="upper right", ncol=1, handlelength=1.5,
                       labelspacing=0.22, borderpad=0.38)
    legend.get_frame().set_linewidth(0.7)

    # conformal time on the top axis
    add_conformal_axis(ax, bg.t, bg.a, major=(-3, -2, -1, -0.5, 0, 0.5),
                       minor=[x for x in np.arange(-3.25, 0.8, 0.25)
                              if x not in (-3, -2, -1, -0.5, 0, 0.5)])

    save_figure(fig, "coarse_graining_window.pdf", args.out)


if __name__ == "__main__":
    main()
