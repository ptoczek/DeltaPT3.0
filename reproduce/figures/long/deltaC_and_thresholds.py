"""Distributions of the per-history collapse thresholds, scenarios A and B, beta/H = 3 to 8 (Fig. fig:deltaC_thresholds of the long paper).

One panel, all rates overlaid, colour for the rate and line style for the scenario. The
left family is the non-linear threshold C_c of Eq. (eq:egs_threshold), evaluated on the
profile shape q of each history. The right family is its linear image delta_c,
Eq. (eq:dc_linear), the one that is compared with delta. Each curve is a Gaussian kernel
density estimate. Triangles at the top mark, per rate, the mean threshold of the 5% of
histories with the largest x, the bar delta_c of Eq. (eq:fast_subs) and its C_c
counterpart (filled for B, open for A).

Inputs: data/reduced/precise_{A,B}.json, data/reduced/tail_threshold_{A,B}.json.
Run: python figures/long/deltaC_and_thresholds.py [--out DIR]
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter

from deltapt.colors import rate_colors
from deltapt.files import load_json, save_figure
from deltapt.style import apply_paper_style

RATES = (3, 4, 5, 6, 7, 8)
LS_B = "-"
LS_A = (0, (4.6, 2.0))
# x ranges of the density estimates, (linear delta_c, non-linear C_c). The thresholds run
# over [0.490, 4/3] and [2/5, 2/3].
EDGES = ((0.45, 1.35), (0.38, 0.68))


def smooth_pdf(v, lo, hi, npts=400):
    """Gaussian kernel density estimate of v on [lo, hi], normalised as a density.

    The bandwidth is Silverman's rule on the robust spread, 0.9 min(std, IQR/1.349)
    N^(-1/5), which does not over-smooth the peak at N of order 10^4.
    """
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    iqr = np.subtract(*np.percentile(v, [75, 25]))
    sig = min(v.std(ddof=1), iqr / 1.349) if iqr > 0 else v.std(ddof=1)
    h = 0.9 * sig * v.size ** (-0.2)
    x = np.linspace(lo, hi, npts)
    z = (x[:, None] - v[None, :]) / h
    y = np.exp(-0.5 * z * z).sum(axis=1) / (v.size * h * np.sqrt(2.0 * np.pi))
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output folder (default: output/)")
    args = parser.parse_args()

    precise = {sc: load_json("reduced", "precise_%s.json" % sc) for sc in ("A", "B")}
    tail = {sc: load_json("reduced", "tail_threshold_%s.json" % sc)["rates"] for sc in ("A", "B")}

    apply_paper_style()
    # fixed canvas and margins, so the axes have w/h = 2.75 on the page
    fig, ax = plt.subplots(figsize=(7.0, 2.886))
    fig.subplots_adjust(left=0.088, right=0.985, bottom=0.178, top=0.969)
    cols = rate_colors(RATES)

    for b in RATES:
        for sc in ("B", "A"):
            rec = precise[sc][str(b)]
            for v, edge in zip((rec["dc"], rec["Cc"]), EDGES):
                xs, ys = smooth_pdf(v, *edge)
                ys = np.where(ys > 0, ys, np.nan)
                if sc == "B":
                    ax.plot(xs, ys, color=cols[b], lw=1.7, ls=LS_B, zorder=4,
                            solid_capstyle="round")
                else:
                    ax.plot(xs, ys, color=cols[b], lw=1.4, ls=LS_A, zorder=5)

    # tail-averaged thresholds, delta_c and C_c, as triangles hanging from the top
    for b in RATES:
        for sc, mfc, ms in (("A", "none", 6.2), ("B", cols[b], 4.6)):
            e = tail[sc][str(b)]["p5"]
            for xv in (e["dc_mean"], e["nl_mean"]):
                ax.plot([xv], [69.2], marker="v", ms=ms, mfc=mfc, mec=cols[b], mew=1.0,
                        ls="none", zorder=6, clip_on=False)

    ax.text(0.553, 21.0, r"non-linear $C_c$", ha="center", va="bottom", fontsize=10.0,
            zorder=7)
    ax.text(0.80, 6.8, r"linear $\delta^{(C)}_c$", ha="center", va="bottom", fontsize=10.0,
            zorder=7)

    ax.set_xlim(0.38, 1.35)
    ax.set_ylim(1e-3, 1.2e2)
    ax.set_yscale("log")
    ax.set_xlabel(r"collapse threshold on the compaction", labelpad=4)
    ax.set_ylabel("probability density")
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=20))
    ax.yaxis.set_minor_locator(
        LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * 0.1), numticks=200))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="major", axis="both", color="0.75", lw=0.5, alpha=0.5, zorder=0)

    legend_style = dict(frameon=True, framealpha=0.92, edgecolor="0.75", fancybox=False,
                        borderpad=0.45)
    rate_handles = [Line2D([], [], color=cols[b], lw=2.4, label="%.0f" % b) for b in RATES]
    leg1 = ax.legend(handles=rate_handles, ncol=3, loc="lower left",
                     bbox_to_anchor=(0.315, 0.02), handlelength=1.6, columnspacing=1.0,
                     handletextpad=0.5, labelspacing=0.30, title=r"rate $\beta/H_\star$",
                     **legend_style)
    leg1.get_frame().set_linewidth(0.7)
    leg1.set_zorder(8)
    leg1.get_title().set_fontsize(plt.rcParams["legend.fontsize"])
    ax.add_artist(leg1)
    scenario_handles = [
        Line2D([], [], color="0.30", lw=1.7, ls=LS_B, marker="v", ms=4.6, mfc="0.30",
               mec="0.30", label="scenario B"),
        Line2D([], [], color="0.30", lw=1.4, ls=LS_A, marker="v", ms=6.2, mfc="none",
               mec="0.30", label="scenario A")]
    leg2 = ax.legend(handles=scenario_handles, ncol=1, loc="upper right",
                     bbox_to_anchor=(0.985, 0.975), handlelength=2.6, handletextpad=0.6,
                     labelspacing=0.32, title="closure", **legend_style)
    leg2.get_frame().set_linewidth(0.7)
    leg2.set_zorder(8)
    leg2.get_title().set_fontsize(plt.rcParams["legend.fontsize"])

    save_figure(fig, "deltaC_and_thresholds.pdf", args.out)


if __name__ == "__main__":
    main()
