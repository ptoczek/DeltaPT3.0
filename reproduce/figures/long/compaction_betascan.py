"""Compaction profiles of the ten largest peaks, scenarios A and B at beta/H = 3 and 6 (Fig. fig:compaction_betascan of the long paper).

Each panel shows, for one scenario and rate, the non-linear compaction C(L, t_L) of every
ball at its own horizon crossing, Eq. (eq:compaction_nl), for the ten histories with the
largest peak. Dots mark (L_max, C(L_max)), Eq. (eq:Lmax_def), and diamonds the threshold
C_c of each history, Eq. (eq:egs_threshold). The grey band and line are the 16-84 range
and the mean of C_c over the 5% of histories with the largest x. The figure uses the
letter style, so that it matches letter_compaction.

Inputs: data/reduced/largest_peaks.json, data/reduced/tail_threshold_{A,B}.json.
Run: python figures/long/compaction_betascan.py [--out DIR]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from deltapt.files import load_json, save_figure
from deltapt.largest_peaks import draw_largest_peaks, legend_entries
from deltapt.style import LETTER_FIGSIZE, apply_letter_style

SCENARIOS = ("A", "B")      # rows
RATES = (3, 6)              # columns


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    peaks = load_json("reduced", "largest_peaks.json")
    tail = {sc: load_json("reduced", "tail_threshold_%s.json" % sc)["rates"] for sc in SCENARIOS}

    apply_letter_style()
    fig, axes = plt.subplots(len(SCENARIOS), len(RATES),
                             figsize=(LETTER_FIGSIZE[0] * len(RATES),
                                      LETTER_FIGSIZE[1] * 0.86 * len(SCENARIOS)),
                             sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(wspace=0.06, hspace=0.08)

    # common y range: above every peak, every own threshold and every tail band
    ytop = 0.05 + max(max(d["C_max"], d["Cc"])
                      for sc in SCENARIOS for b in RATES for d in peaks[sc][str(b)]["top"])
    ytop = max(ytop, 0.05 + max(tail[sc][str(b)]["p5"]["nl_84"]
                                for sc in SCENARIOS for b in RATES)) + 0.07

    for row, sc in enumerate(SCENARIOS):
        for col, b in enumerate(RATES):
            ax = axes[row, col]
            draw_largest_peaks(ax, peaks[sc][str(b)], tail[sc][str(b)]["p5"], b)
            ax.set_ylim(-0.1, ytop)
            if row == len(SCENARIOS) - 1:
                ax.set_xlabel(r"Ball radius $L\,\mathcal{H}_{\max}$")
            if col == 0:
                ax.set_ylabel(r"$C(L)$ at horizon crossing")
            ax.text(0.97, 0.96, r"(%s) scenario %s, $\beta/H_\star=%d$"
                    % ("abcd"[row * len(RATES) + col], sc, b),
                    transform=ax.transAxes, ha="right", va="top", fontsize=13,
                    bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5), zorder=10)

    handles, labels = legend_entries()
    fig.legend(handles=handles, labels=labels, loc="lower center",
               bbox_to_anchor=(0.5, 0.945), ncol=3, fontsize=12.5, columnspacing=1.4)
    fig.subplots_adjust(top=0.93)
    save_figure(fig, "compaction_betascan.pdf", args.out)


if __name__ == "__main__":
    main()
