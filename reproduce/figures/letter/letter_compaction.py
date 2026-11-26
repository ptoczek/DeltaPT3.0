"""Compaction profiles of the ten largest peaks, scenario A at beta/H = 3 (Fig. fig:compaction of the letter).

The non-linear compaction C(L, t_L) of every ball at its own horizon crossing, for the ten
histories of scenario A at beta/H_* = 3 with the largest peak. Dots mark the collapse
scale L_max and its peak, diamonds the threshold C_c of each history, computed with the
radiation-fluid threshold from the shape of its own profile. The grey band and line are
the 16-84 range and the mean of C_c over the 5% of histories with the largest x.

Inputs: data/reduced/largest_peaks.json, data/reduced/tail_threshold_A.json.
Run: python figures/letter/letter_compaction.py [--out DIR]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from deltapt.files import load_json, save_figure
from deltapt.largest_peaks import draw_largest_peaks, legend_entries
from deltapt.style import LETTER_FIGSIZE, apply_letter_style

SCENARIO = "A"
BETA = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    peaks = load_json("reduced", "largest_peaks.json")[SCENARIO][str(BETA)]
    tail = load_json("reduced", "tail_threshold_%s.json" % SCENARIO)["rates"][str(BETA)]["p5"]

    apply_letter_style()
    fig, ax = plt.subplots(figsize=LETTER_FIGSIZE)
    draw_largest_peaks(ax, peaks, tail, BETA)
    ytop = 0.05 + max(max(d["C_max"] for d in peaks["top"]),
                      max(d["Cc"] for d in peaks["top"]), tail["nl_84"])
    ax.set_ylim(-0.1, ytop)
    ax.set_xlabel(r"Ball radius $L\,\mathcal{H}_{\max}$")
    ax.set_ylabel(r"$\langle\delta^{(C)}\rangle_{L,{\rm nl}}$ at horizon crossing")

    handles, labels = legend_entries()
    ax.legend(handles=handles, labels=labels, loc="lower center",
              bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=12.5, columnspacing=1.2)
    save_figure(fig, "letter_compaction.pdf", args.out)


if __name__ == "__main__":
    main()
