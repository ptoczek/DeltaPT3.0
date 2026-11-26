"""Survival P(>x) of the collapse ratio x = delta^(C)/delta^(C)_c, and its samples.

Two samples measure x at each rate beta/H_*.

    precise   each history on its own collapse scale L_max and its own threshold
              delta_c(q), data/reduced/precise_<S>.json, about 2.5e4 histories per rate
    fast      one scale, (L calH_max)^-1 = 0.8, and one threshold per rate (the tail
              threshold of tail_threshold_<S>.json), data/reduced/fast_<S>.npz, 1e6
              histories per rate

Both survivals are normalised to the histories attempted, so a history discarded by the
precise reduction counts as one that does not collapse.

The fitted continuations of the precise tail, Eq. (eq:tail_forms), are read from
data/reduced/tail_fits_<S>.json (pipeline/fit_tails.py).

Used by pipeline/fit_tails.py, figures/long/pdf_deltaC.py, the letter survival figure,
and the two long-paper survival figures, whose common layout is at the end of the module.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter
from scipy.stats import beta as beta_distribution

from deltapt.colors import rate_colors
from deltapt.files import data_path, load_json
from deltapt.style import apply_paper_style
from deltapt.tails import surv as deltafit2_survival

RATES = (3, 4, 5, 6, 7, 8)                 # rates of the production runs


def load_fast(scenario, beta, single_precision=False):
    """Fast delta^(C) of one scenario at one rate, finite values sorted descending.

    single_precision rounds the values to float32 and back. The scenario B tail fits and
    the long-paper survival figure were made from a float32 copy of the B sample, so this
    reproduces them exactly.
    """
    with np.load(data_path("reduced", f"fast_{scenario}.npz")) as f:
        x = f[f"dC_{beta}"]
    if single_precision:
        x = x.astype(np.float32).astype(np.float64)
    return x


def load_precise(scenario):
    """The precise reduction of one scenario, as a dict keyed by the rate as a string."""
    return load_json("reduced", f"precise_{scenario}.json")


def precise_ratio(entry):
    """Collapse ratios of one rate of load_precise(), sorted descending, and the number of
    histories attempted."""
    return np.sort(np.asarray(entry["ratio"], float))[::-1], int(entry["n_tot"])


def empirical_survival(x, n):
    """P(>x) at the points of the descending sample x, out of n histories attempted."""
    return np.arange(1, x.size + 1) / n


def binomial_band(kmax, n, level=0.6827):
    """Clopper-Pearson interval on S = k/n for k = 1..kmax (68% by default)."""
    k = np.arange(1, kmax + 1, dtype=float)
    a = 1.0 - level
    return (beta_distribution.ppf(a / 2, k, n - k + 1),
            beta_distribution.ppf(1 - a / 2, k + 1, n - k))


def band_ranks(size):
    """Ranks at which the band is drawn: every one of the first 300, where it is wide,
    then 600 log-spaced ones."""
    sel = np.unique(np.r_[np.arange(min(300, size)),
                          np.geomspace(300, size, 600).astype(int) - 1])
    return sel[sel < size]


def tail_survival(form, p, x):
    """One continuation of Eq. (eq:tail_forms), with the parameters p of the fit_params
    entry of tail_fits_<S>.json."""
    x = np.asarray(x, float)
    if form == "compressed":
        return np.exp(p.get("log_A", 0.0) - (x / p["x0"]) ** p["c"])
    if form == "exponential":
        return p["A"] * np.exp(-p["lam"] * x)
    if form == "gaussian":
        return p["A"] * np.exp(-p["lam2"] * x ** 2)
    if form == "deltafit2":
        return deltafit2_survival(x, p["log_N"], p["eps"], p["mu"], np.log(p["lam"]), p["b"])
    raise ValueError(form)


# The two long-paper survival figures, Figs. fig:survival and fig:survival_forms, share
# their data, layout and style: one panel per scenario, the precise survival at
# beta/H_* = 3..6 with its band, and fitted continuations to x = 1.

FIGURE_RATES = (3, 4, 5, 6)
XMAX = 1.3
FORMS = ("exponential", "compressed", "gaussian", "deltafit2")
DASHES = dict(fast=(0, (4.0, 2.2)), compressed=(0, (1.0, 1.6)), exponential=(0, (7.0, 2.2)),
              gaussian=(0, (5.0, 1.6, 1.2, 1.6)),
              deltafit2=(0, (3.0, 1.3, 1.0, 1.3, 1.0, 1.3)))
LW_PRECISE, LW_FAST, LW_FIT = 2.0, 1.2, 1.4
# small legends with thin square frames inside the panels
LEGEND_KW = dict(fontsize=8.4, title_fontsize=8.4, framealpha=0.95, edgecolor="0.75",
                 fancybox=False, borderpad=0.45, labelspacing=0.3, handletextpad=0.5)
# the colour of each rate is the one it has in the other figures, where beta/H_* = 3..8
COLORS = dict(zip(RATES, rate_colors(len(RATES))))


def load_precise_tails(scenario):
    """Per rate of FIGURE_RATES: the precise sample (x, n), its band (lo, hi), the joint
    fit parameters of the four forms, the lower edge of the fit window x_fit_lo, and the
    tail threshold dc_fast of the fast sample."""
    precise = load_precise(scenario)
    fits = load_json("reduced", f"tail_fits_{scenario}.json")
    out = {}
    for beta in FIGURE_RATES:
        x, n = precise_ratio(precise[str(beta)])
        lo, hi = binomial_band(x.size, n)
        entry = fits["precise"][str(beta)]
        out[beta] = dict(x=x, n=n, lo=lo, hi=hi, fit=entry["fit_params"],
                         x_fit_lo=float(entry["x_fit_lo"]),
                         dc_fast=float(fits["dc_fast_table"][str(beta)]))
    return out


def survival_figure():
    """The two-panel canvas, scenario A left and scenario B right."""
    apply_paper_style()
    plt.rcParams["savefig.bbox"] = "standard"      # the panel geometry below is final
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.098, right=0.985, bottom=0.125, top=0.975, wspace=0.06)
    return fig, axs


def draw_collapse_region(ax):
    """Light grey where x >= 1, the patches that collapse."""
    ax.axvspan(1.0, XMAX, color="0.93", lw=0, zorder=0)
    ax.axvline(1.0, color="0.15", lw=1.0, zorder=1)


def draw_precise(ax, d, color):
    """The precise survival as a step curve, over its 68% binomial band."""
    x, sel = d["x"], band_ranks(d["x"].size)
    ax.fill_between(x[sel], d["lo"][sel], d["hi"][sel], step="post", color=color,
                    alpha=0.22, lw=0, zorder=2)
    ax.step(x, empirical_survival(x, d["n"]), where="post", color=color, lw=LW_PRECISE,
            zorder=4)


def format_axes(ax):
    ax.set_yscale("log")
    ax.set_xlim(0.0, XMAX)
    ax.set_ylim(1e-12, 2.0)
    ax.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1])
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=40))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9, 1.1], minor=True)


def label_panels(axs):
    """Panel tags (left of the x = 1 line, above the curves), axis labels and grid."""
    for ax, text in zip(axs, ("(a) scenario A", "(b) scenario B")):
        ax.text(0.96 / XMAX, 0.965, text, transform=ax.transAxes, ha="right", va="top",
                zorder=9, fontsize=10.0)
    axs[0].set_ylabel(r"$P(>x)$")
    for ax in axs:
        ax.set_xlabel(r"collapse ratio $x=\delta^{(C)}/\delta^{(C)}_c$")
        ax.grid(which="major", axis="both", color="0.75", lw=0.5, alpha=0.5, zorder=0)


def rate_legend(ax):
    """Legend of the rate colours, kept when a second legend is added to the same axes."""
    legend = ax.legend(handles=[Line2D([], [], color=COLORS[b], lw=LW_PRECISE)
                                for b in FIGURE_RATES],
                       labels=["%d" % b for b in FIGURE_RATES], title=r"rate $\beta/H_\star$",
                       ncol=2, loc="lower left", handlelength=1.8, columnspacing=1.0,
                       **LEGEND_KW)
    ax.add_artist(legend)
    return legend


def frame_legends(legends):
    for legend in legends:
        legend.get_frame().set_linewidth(0.7)
        legend.set_zorder(9)
