"""The precise survival and its four continuations to x = 1 (Fig. fig:survival_forms of the long paper).

One panel per scenario, at beta/H_* = 3..6. Solid: the precise survival P(>x), normalised
to the histories attempted, over its 68% binomial band. Broken lines: the four forms of
Eq. (eq:tail_forms), each fitted jointly over the rates, Eq. (eq:joint_fit), drawn from
the lower edge of the fit window to the panel edge.

Inputs: data/reduced/{precise,tail_fits}_{A,B}.json
Run: python figures/long/survival_forms.py [--out DIR]
"""
import argparse

import numpy as np
from matplotlib.lines import Line2D

from deltapt.files import save_figure
from deltapt.survival import (COLORS, DASHES, FIGURE_RATES, FORMS, LEGEND_KW, LW_FIT,
                              LW_PRECISE, XMAX, draw_collapse_region, draw_precise,
                              format_axes, frame_legends, label_panels, load_precise_tails,
                              rate_legend, survival_figure, tail_survival)


def draw(ax, data):
    draw_collapse_region(ax)
    for beta in FIGURE_RATES:
        d, color = data[beta], COLORS[beta]
        draw_precise(ax, d, color)
        xx = np.linspace(d["x_fit_lo"], XMAX, 300)
        for form in FORMS:
            if d["fit"].get(form):
                ax.plot(xx, tail_survival(form, d["fit"][form], xx), color=color, lw=LW_FIT,
                        ls=DASHES[form], zorder=3.5)
    format_axes(ax)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    fig, axs = survival_figure()
    draw(axs[0], load_precise_tails("A"))
    draw(axs[1], load_precise_tails("B"))
    label_panels(axs)

    grey = "0.25"
    legends = [rate_legend(axs[0])]
    legend = axs[1].legend(
        handles=[Line2D([], [], color=grey, lw=LW_PRECISE)] +
                [Line2D([], [], color=grey, lw=LW_FIT, ls=DASHES[f]) for f in FORMS],
        labels=["precise", "exp.", "comp.", "gauss", "DF2"], title="continuation",
        loc="lower left", handlelength=2.6, **LEGEND_KW)
    axs[1].add_artist(legend)
    legends.append(legend)
    frame_legends(legends)
    save_figure(fig, "survival_forms.pdf", args.out)


if __name__ == "__main__":
    main()
