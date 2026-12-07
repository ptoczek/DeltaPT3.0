"""Survival P(>x) of the collapse ratio, precise and fast, continued to x = 1 (Fig. fig:survival of the long paper).

One panel per scenario, at beta/H_* = 3..6, normalised to the histories attempted.
Solid: the precise survival, each history on its own collapse scale and threshold, over
its 68% binomial band. Dashed: the fast survival, one scale and the tail threshold of the
rate for every history. Dotted: the compressed exponential of Eq. (eq:S_comp), fitted
jointly over the rates on the 1% of histories with the largest x. Wide band: the range
of the four forms of Eq. (eq:tail_forms). Both are drawn from the lower edge of the fit
window on. Open markers on x = 1: the P(>1) at which
f_PBH = 1, Eq. (eq:Omega_PBH), for four reheating temperatures.

Inputs: data/reduced/{precise,tail_fits,fast}_{A,B}.*
Run: python figures/long/survival_tailforms.py [--out DIR]
"""
import argparse

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from deltapt.files import save_figure
from deltapt.survival import (COLORS, DASHES, FIGURE_RATES, FORMS, LEGEND_KW, LW_FAST,
                              LW_FIT, LW_PRECISE, XMAX, draw_collapse_region, draw_precise,
                              empirical_survival, format_axes, frame_legends, label_panels,
                              load_fast, load_precise_tails, rate_legend, survival_figure,
                              tail_survival)

# f_PBH = NORM beta_PBH T_reh/GeV, Eq. (eq:Omega_PBH): 2e8/(Omega_DM h^2) with
# Omega_DM h^2 = 0.12, times [H(t_L)/H_*]^{1/2} set to 0.6.
NORM = 1.0e9
# beta_PBH/P(>1): K = 3 times the mean over beta/H_* = 3..8 of the precise
# choptuik_factor in tail_fits_<S>.json (the weighted integral of Eq. (eq:beta_by_parts)
# over the bare P(>1)), rounded.
BETA_OVER_P1 = {"A": 0.71, "B": 0.55}
# reheating temperatures of the markers, in GeV
T_MARKERS = ((1e-3, "o", r"$10^{-3}$"), (1e-1, "s", r"$10^{-1}$"), (10.0, "^", r"$10$"),
             (1e3, "D", r"$10^{3}$"))


def load(scenario):
    data = load_precise_tails(scenario)
    for beta, d in data.items():
        # the float32 copy of the scenario B sample is the one the fits were made on
        d["fast"] = load_fast(scenario, beta, single_precision=scenario == "B") / d["dc_fast"]
    return data


def draw(ax, data, scenario):
    draw_collapse_region(ax)
    for T, marker, _ in T_MARKERS:
        ax.plot([1.0], [1.0 / (NORM * BETA_OVER_P1[scenario] * T)], marker=marker, ms=6,
                color="0.1", mfc="white", mew=1.2, ls="none", zorder=8, clip_on=False)
    for beta in FIGURE_RATES:
        d, color = data[beta], COLORS[beta]
        ax.step(d["fast"], empirical_survival(d["fast"], d["fast"].size), where="post",
                color=color, lw=LW_FAST, ls=DASHES["fast"], zorder=3)
        draw_precise(ax, d, color)
        xx = np.linspace(d["x_fit_lo"], XMAX, 300)
        S4 = np.array([tail_survival(f, d["fit"][f], xx) for f in FORMS if d["fit"].get(f)])
        ax.fill_between(xx, S4.min(axis=0), S4.max(axis=0), color=color, alpha=0.16, lw=0,
                        zorder=2)
        xc = xx                     # the fit uses only the window, so it is drawn from there
        ax.plot(xc, tail_survival("compressed", d["fit"]["compressed"], xc), color=color,
                lw=LW_FIT, ls=DASHES["compressed"], zorder=3.5)
    format_axes(ax)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    fig, axs = survival_figure()
    draw(axs[0], load("A"), "A")
    draw(axs[1], load("B"), "B")
    label_panels(axs)

    grey = "0.25"
    legends = [rate_legend(axs[0])]
    legend = axs[1].legend(handles=[
        Line2D([], [], color=grey, lw=LW_PRECISE),
        Line2D([], [], color=grey, lw=LW_FAST, ls=DASHES["fast"]),
        Line2D([], [], color=grey, lw=LW_FIT, ls=DASHES["compressed"]),
        Patch(facecolor=grey, alpha=0.16, edgecolor="none")],
        labels=["precise", "fast", "compressed exp.", "four tail forms"], title="estimate",
        loc="lower left", handlelength=2.4, **LEGEND_KW)
    axs[1].add_artist(legend)
    legends.append(legend)
    legends.append(axs[0].legend(
        handles=[Line2D([], [], marker=marker, ms=5.5, color="0.1", mfc="white", mew=1.1,
                        ls="none") for _, marker, _ in T_MARKERS],
        labels=[label for _, _, label in T_MARKERS], title=r"$T_{\rm reh}$ [GeV]", ncol=2,
        loc="lower center", bbox_to_anchor=(0.50, 0.0), handlelength=1.0,
        columnspacing=0.8, **LEGEND_KW))
    frame_legends(legends)
    save_figure(fig, "survival_tailforms.pdf", args.out)


if __name__ == "__main__":
    main()
