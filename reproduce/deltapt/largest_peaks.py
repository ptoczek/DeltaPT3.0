"""Panel of the ten largest compaction peaks, shared by compaction_betascan and letter_compaction.

draw_largest_peaks() draws, for one scenario and rate of data/reduced/largest_peaks.json,
the profile C(L, t_L) of each of the ten histories, a dot at its peak (L_max, C_max) and a
diamond at its own threshold C_c, against L calH_max. Behind them it draws the 16-84
range (grey band) and the mean (grey line) of C_c over the 5% of histories with the
largest x, from data/reduced/tail_threshold_<scenario>.json. Radii with L calH_max < 1
never re-enter the horizon and are hatched.
"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from deltapt.colors import LETTER_BLUE, LETTER_GREEN, LETTER_OLIVE, LETTER_RED

# 1/calH_max in units of 1/H_*, as bracketed by the radius grid of the production: the
# geometric mean of the largest radius that never re-enters and the smallest that does,
# rounded to three digits (data/reduced/inv_calH_max.json holds the unrounded values).
INV_CALH_MAX = {3: 0.569, 6: 0.542}

# Ten colours, from the largest peak to the tenth. They contain the letter palette and
# are ordered around the hue wheel.
PEAK_COLORS = ["#7c2f34", LETTER_RED, "#d98526", "#6d5921", LETTER_OLIVE,
               LETTER_GREEN, LETTER_BLUE, "#1a4991", "#791a91", "#d9267a"]


def draw_largest_peaks(ax, peaks, tail, beta):
    """Draw one panel. peaks is largest_peaks.json[scenario][beta], tail the p5 record
    of tail_threshold_<scenario>.json at that rate."""
    h = 1.0 / INV_CALH_MAX[beta]
    r = np.asarray(peaks["L"]) * h
    ax.axhspan(tail["nl_16"], tail["nl_84"], color="0.80", lw=0, zorder=0)
    ax.axhline(tail["nl_mean"], color="0.45", lw=1.0, zorder=0.5)
    ntop = len(peaks["top"])
    for i, d in enumerate(peaks["top"]):
        c = PEAK_COLORS[i]
        z = 4 + 0.1 * (ntop - i)         # the largest peak on top
        # the two innermost radii never re-enter and are not drawn
        ax.plot(r[2:], np.asarray(d["C"])[2:], color=c, lw=1.7, zorder=z)
        ax.plot([d["L_max"] * h], [d["C_max"]], "o", color=c, ms=6.5, mec="white",
                mew=0.8, zorder=z + 1)
        ax.plot([d["L_max"] * h], [d["Cc"]], marker="D", ms=6.5, color=c, mfc="white",
                mew=1.6, ls="none", zorder=z + 1)
    ax.axvspan(0.9, 1.0, facecolor="none", edgecolor="0.6", hatch="\\\\", lw=0, zorder=0)
    ax.set_xlim(0.9, r[-3])


def legend_entries():
    """Handles and labels of the legend of the two figures."""
    handles = [Line2D([], [], color="0.3", lw=1.7, marker="o", ms=6, mec="white"),
               Line2D([], [], marker="D", ms=6, color="0.3", mfc="white", mew=1.6, ls="none"),
               Patch(facecolor="0.80", edgecolor="none")]
    labels = ["10 largest peaks", "their own thresholds",
              r"threshold of the top $5\%$ patches, $1\sigma$"]
    return handles, labels
