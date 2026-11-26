"""Probability density of the comoving density contrast on the fast ball (Fig. fig:pdf_deltaC of the long paper).

P(delta^(C); L_*), the distribution the fast estimate integrates, Eq. (eq:beta_fast).
One panel per scenario, one curve per rate beta/H_* = 3..8, each from the 1e6 histories
of the fast sample: the linear comoving density contrast on the ball
(L calH_max)^-1 = 0.8, read at its own horizon crossing. Fixed bins of width DX, and a
bin is drawn only if it holds at least NMIN histories, so the last points are not
single-history noise. The grey band is the analytic range of the linear threshold
delta_c of Eq. (eq:dc_linear), which every history's own threshold falls in.

Inputs: data/reduced/fast_{A,B}.npz. Run: python figures/long/pdf_deltaC.py [--out DIR]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from deltapt.colors import rate_colors
from deltapt.files import save_figure
from deltapt.style import apply_paper_style
from deltapt.survival import RATES, load_fast

DX = 0.02                  # bin width
NMIN = 5                   # fewest histories in a drawn bin
# Range of delta_c = 2f [1 - sqrt(1 - C_c/f)], Eq. (eq:dc_linear), with f = 2/3, as C_c of
# Eq. (eq:egs_threshold) runs from 2/5 (delta_c = 0.490) to f (delta_c = 4/3).
DC_MIN, DC_MAX = 2 * (2 / 3) * (1 - np.sqrt(1 - 0.4 / (2 / 3))), 4 / 3


def panel_tag(ax, text):
    ax.text(0.028, 0.972, text, transform=ax.transAxes, ha="left", va="top",
            fontsize=12.0, zorder=6,
            bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="0.75", lw=0.7, alpha=0.92))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    apply_paper_style()
    colors = rate_colors(RATES)
    edges = np.arange(-1.3, 1.5 + DX / 2, DX)
    mid = 0.5 * (edges[1:] + edges[:-1])

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.97, wspace=0.06)
    for ax, scenario, tag in zip(axs, ["A", "B"], ["(a) scenario A", "(b) scenario B"]):
        ax.axvspan(DC_MIN, DC_MAX, color="0.90", lw=0, zorder=0)
        for beta in RATES:
            x = load_fast(scenario, beta)
            n, _ = np.histogram(x, edges)
            density = np.where(n >= NMIN, n / (x.size * DX), np.nan)
            ax.plot(mid, density, color=colors[beta], lw=1.4, zorder=3)
        ax.set_yscale("log")
        ax.set_xlim(-1.05, 1.2)
        ax.set_ylim(1e-4, 1.5e3)
        ax.set_xlabel(r"comoving density contrast $\delta^{(C)}$")
        panel_tag(ax, tag)
    axs[0].set_ylabel(r"probability density")

    handles = [Line2D([], [], color=colors[b], lw=1.6, label=r"$%d$" % b) for b in RATES]
    legend = axs[1].legend(handles=handles, ncol=2, loc="upper right",
                           title=r"$\beta/H_\star$", frameon=True)
    legend.get_title().set_fontsize(plt.rcParams["legend.fontsize"])
    axs[0].legend(handles=[Patch(fc="0.90", ec="none", label=r"range of $\delta^{(C)}_c$")],
                  loc="upper right", frameon=True)
    save_figure(fig, "pdf_deltaC.pdf", args.out)


if __name__ == "__main__":
    main()
