"""Each history's own threshold against its own compaction, scenarios A and B, beta/H = 3 to 6 (Fig. fig:dcc_vs_dc of the long paper).

One panel per rate. Each point is one history, at (delta, delta_c): the density contrast
on its collapse scale at re-entry and the linear threshold of its own profile,
Eq. (eq:dc_linear). Collapse is delta >= delta_c, the shaded half below the diagonal, and
the histories that reach it are circled. The right axis of the right column reads the same
threshold as the non-linear compaction C_c = delta_c - delta_c^2/(4f), Eq. (eq:C_delta_map).

Inputs: data/reduced/precise_{A,B}.json. Run: python figures/long/deltaCc_vs_deltaC.py [--out DIR]
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from deltapt.files import load_json, save_figure
from deltapt.style import apply_paper_style
from deltapt.threshold import F_W

RATES = (3, 4, 5, 6)
SCENARIOS = ("A", "B")
COLORS = {"A": "#0072B2", "B": "#D55E00"}      # Okabe-Ito blue and vermillion
SHADE = dict(color="0.55", alpha=0.10)          # the collapse region


def compaction_of(d):
    """Non-linear compaction of a linear contrast, C = delta - delta^2/(4f), Eq. (eq:C_delta_map)."""
    d = np.asarray(d, float)
    return d - d * d / (4.0 * F_W)


def contrast_of(C):
    """Its inverse on the growing branch delta < 2f, Eq. (eq:dc_linear)."""
    C = np.minimum(np.asarray(C, float), F_W)
    return 2.0 * F_W * (1.0 - np.sqrt(1.0 - C / F_W))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    precise = {sc: load_json("reduced", "precise_%s.json" % sc) for sc in SCENARIOS}

    apply_paper_style()
    fs = 10.0
    plt.rcParams.update({
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.labelsize": fs,
        "ytick.labelsize": fs,
        "legend.fontsize": fs,
        "axes.labelsize": 11.0,
    })
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.9), squeeze=False, sharex=True,
                             sharey=True)
    lo, hi = -0.35, 1.45
    for j, b in enumerate(RATES):
        ax = axes[j // 2][j % 2]
        ax.fill_between([lo, hi], lo, [lo, hi], lw=0, zorder=0, **SHADE)
        ax.plot([lo, hi], [lo, hi], color="0.25", lw=1.0)
        for sc in SCENARIOS:
            rec = precise[sc][str(b)]
            x = np.asarray(rec["C"], float)          # delta at L_max
            y = np.asarray(rec["dc"], float)         # its own threshold
            ax.scatter(x, y, s=4.5, alpha=0.22, color=COLORS[sc], lw=0, rasterized=True,
                       zorder=2)
            reach = x >= y
            if reach.any():
                ax.scatter(x[reach], y[reach], s=16, facecolors="none",
                           edgecolors=COLORS[sc], lw=0.7, zorder=6)
        # 1.4 holds every history, so none is pinned to the right spine
        ax.set_xlim(0.0, 1.40)
        ax.set_ylim(0.45, 1.15)
        # The tag sits in the empty strip at the top, left of the diagonal: no history
        # with delta > 0.4 has a threshold above 0.92.
        ax.text(0.30, 0.955, r"(%s) $\beta/H_\star=%d$" % ("abcd"[j], b), fontsize=fs,
                transform=ax.transAxes, ha="left", va="top")
        ax.grid(alpha=0.22, lw=0.4, color="0.5")
        for spine in ax.spines.values():
            spine.set_color("0.45")
        if j >= 2:
            ax.set_xlabel(r"linear contrast density $\delta^{(C)}(t_L,\,L_{\rm max})$")
        if j % 2 == 0:
            ax.set_ylabel(r"linear threshold $\delta^{(C)}_c$")
        # the same threshold, read as the non-linear compaction, replaces the mirrored
        # delta_c ticks on the right spine of every panel, labelled in the right column
        ax.tick_params(axis="y", which="both", right=False)
        sec = ax.secondary_yaxis("right", functions=(compaction_of, contrast_of))
        sec.yaxis.set_major_locator(MultipleLocator(0.1))
        sec.yaxis.set_minor_locator(MultipleLocator(0.05))
        sec.tick_params(axis="y", which="both", direction="in", labelright=j % 2 == 1)
        sec.spines["right"].set_color("0.45")
        if j % 2 == 1:
            sec.set_ylabel(r"non-linear threshold $C_c$")

    handles = [Line2D([], [], marker="o", ls="none", ms=5.0, color=COLORS[sc],
                      label="scenario %s" % sc) for sc in SCENARIOS]
    handles.append(Line2D([], [], marker="o", ls="none", ms=4.0, mfc="none", mec="0.3",
                          mew=0.7, label="reaches its threshold"))
    handles.append(Line2D([], [], color="0.25", lw=1.0, label=r"$\delta^{(C)}=\delta^{(C)}_c$"))
    # the swatch is the shading as it lands on white, drawn opaque so its outline shows
    shade_on_white = str(1.0 - SHADE["alpha"] * (1.0 - float(SHADE["color"])))
    handles.append(Patch(lw=0.5, ec="0.6", fc=shade_on_white, label="collapse region"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, -0.008), handletextpad=0.5, columnspacing=1.0,
               labelspacing=0.35)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, "deltaCc_vs_deltaC.pdf", args.out, dpi=300)


if __name__ == "__main__":
    main()
