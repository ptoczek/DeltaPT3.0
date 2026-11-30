"""Density of the collapse ratio split by the collapse scale (Fig. fig:ratio_by_Lmax of the long paper).

One panel per rate, beta/H_* = 3 to 6, for the precise scenario B population. The kept
histories of each rate are split into the four quartiles of L_max, and each quartile
shows the density of x = delta/delta_c, Eq. (eq:ratio_def), as a kernel estimate with its
1 sigma bootstrap band. The quartiles are taken in L_max within each rate, so their
ranges in L_max calH_max differ slightly between rates. The legend gives each range
rounded to one decimal, the precision at which the four rates agree.

Inputs: data/reduced/precise_B.json, data/reduced/inv_calH_max.json.
Run: python figures/long/ratio_by_Lmax.py [--out DIR]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter

from deltapt.colors import rate_colors
from deltapt.files import load_json, save_figure
from deltapt.scale_bands import quantile_bands, smooth_pdf_ci
from deltapt.style import apply_paper_style

BETAS = (3, 4, 5, 6)
NBAND = 4
YFLOOR = 1e-3            # bottom of every panel, where the bootstrap bands are clamped


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    apply_paper_style()
    precise = load_json("reduced", "precise_B.json")
    inv_calH_max = load_json("reduced", "inv_calH_max.json")
    # The quartiles are ordered, so they take the ordered ramp of the paper.
    colors = rate_colors(NBAND)

    # 7.0 in wide, included at \textwidth. The canvas, not a tight bounding box, fixes
    # the aspect ratio.
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 2.55 * 2 + 0.45),
                             sharex=True, sharey=True)
    left, right, bottom, top = 0.088, 0.985, 0.089, 0.985
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top,
                        wspace=0.05, hspace=0.07)
    fig.supxlabel(r"collapse ratio $x=\delta^{(C)}/\delta^{(C)}_c$",
                  x=0.5 * (left + right), y=0.006, va="bottom",
                  fontsize=plt.rcParams["axes.labelsize"])
    fig.supylabel("probability density", x=0.006, y=0.5 * (bottom + top), ha="left",
                  fontsize=plt.rcParams["axes.labelsize"])
    axes = axes.ravel()

    # L_max calH_max range of each quartile at each rate, for the legend
    band_lo = [[] for _ in range(NBAND)]
    band_hi = [[] for _ in range(NBAND)]

    for j, (ax, beta) in enumerate(zip(axes, BETAS)):
        pop = precise[str(beta)]
        x = np.asarray(pop["ratio"], float)
        L_max = np.asarray(pop["Lmax"], float)
        inv_H = inv_calH_max[str(beta)]

        edges, bands = quantile_bands(L_max, NBAND, min_count=30)
        for i, mask in bands:
            band_lo[i].append((edges[i] if i else L_max.min()) / inv_H)
            band_hi[i].append(edges[i + 1] / inv_H)
            xs, ys, ylo, yhi = smooth_pdf_ci(x[mask], 0.0, max(1.05, x.max() * 1.02),
                                             floor=YFLOOR)
            ax.fill_between(xs, ylo, yhi, color=colors[i], alpha=0.30, lw=0.0, zorder=2)
            ax.plot(xs, np.where(ys > 0, ys, np.nan), lw=1.7, color=colors[i],
                    solid_capstyle="round", zorder=4)

        ax.axvline(1.0, color="k", ls="--", lw=1.1, zorder=5)     # collapse threshold
        ax.set_yscale("log")
        ax.set_ylim(YFLOOR, 3e1)
        ax.set_xlim(-0.04, 1.13)
        ax.xaxis.set_minor_locator(AutoMinorLocator(4))
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=20))
        ax.yaxis.set_minor_locator(
            LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * 0.1), numticks=200))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.text(0.40, 0.955, r"(%s)  $\beta/H_\star=%.0f$" % ("abcd"[j], beta),
                transform=ax.transAxes, ha="left", va="top",
                fontsize=plt.rcParams["legend.fontsize"], zorder=9)
        ax.grid(which="major", axis="both", color="0.75", lw=0.5, alpha=0.5, zorder=0)

    # One legend for the figure, in the last panel, where the curves stop short of x = 1.
    handles = [Line2D([], [], color=colors[i], lw=2.4,
                      label=r"$%.1f$" % min(band_lo[i]) + "–"
                            + r"$%.1f$" % max(band_hi[i]))
               for i in range(NBAND)]
    leg = axes[-1].legend(handles=handles, ncol=1, loc="center right",
                          bbox_to_anchor=(0.90, 0.50), frameon=True, framealpha=0.92,
                          edgecolor="0.75", fancybox=False, handlelength=1.6,
                          handletextpad=0.5, labelspacing=0.30, borderpad=0.45,
                          title=r"$L_{\rm max}\mathcal{H}_{\max}$")
    leg.get_frame().set_linewidth(0.7)
    leg.set_zorder(8)
    leg.get_title().set_fontsize(plt.rcParams["legend.fontsize"])

    save_figure(fig, "ratio_by_Lmax.pdf", args.out)


if __name__ == "__main__":
    main()
